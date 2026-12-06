# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pin StreamingBench annotations and download selected ZIP members only."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import random
import re
import struct
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path

GIT_REVISION = "89299232c4cc1cc3721951173c5f107b48cf6877"
HF_REVISION = "48872fa707124474ce4c5172ddc58efb8bc88058"
CALIBRATION = {"real": (37, 234, 236, 237), "sqa": (9, 12, 14, 15)}
SEED = 20261128
MANIFEST_VERSION = 2


class MediaValidationError(ValueError):
    """A downloaded source cannot satisfy the frozen frame protocol."""


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def emit(event: str, **values: object) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def request(url: str, *, headers: dict | None = None, method: str = "GET"):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}, method=method), timeout=60)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 8))
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """Seekable HTTP Range input for zipfile, with a single small read cache."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with request(url, headers={"Range": "bytes=0-0"}) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not re.fullmatch(r"bytes 0-0/\d+", content_range):
                raise ValueError("Media host did not honor the bounded HTTP range")
            self.size = int(content_range.rsplit("/", 1)[1])
            response.read()
        self.cache_start, self.cache = 0, b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = offset + (self.position if whence == io.SEEK_CUR else self.size if whence == io.SEEK_END else 0)
        if position < 0:
            raise ValueError("Negative remote-file offset")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size <= 0:
            return b""
        offset = self.position - self.cache_start
        if not 0 <= offset <= len(self.cache) - size:
            end = min(self.size, self.position + max(size, 65536)) - 1
            with request(self.url, headers={"Range": f"bytes={self.position}-{end}"}) as response:
                expected = f"bytes {self.position}-{end}/{self.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Remote ZIP range response changed")
                self.cache = response.read()
                if len(self.cache) != end - self.position + 1:
                    raise ValueError("Incomplete remote ZIP range")
            self.cache_start, offset = self.position, 0
        result = self.cache[offset : offset + size]
        self.position += len(result)
        return result


def timestamp(value: str) -> float:
    fields = [float(part) for part in value.split(":")]
    if len(fields) not in (2, 3) or any(not math.isfinite(part) or part < 0 for part in fields):
        raise ValueError(f"Invalid annotation timestamp: {value!r}")
    return sum(part * 60**index for index, part in enumerate(reversed(fields)))


def normalize(rows: list, subset: str) -> tuple[list[dict], list[dict]]:
    cases, excluded = [], []
    for row in rows:
        name = Path(row["video_path"]).name
        number = int(re.fullmatch(rf"sample_(\d+)_{subset}\.mp4", name)[1])
        # Pinned official sample16 contains the same pictures as sample37,
        # but its 327s/481s grill-pan questions do not match that media.
        if subset == "real" and number == 16:
            excluded.append({"id": "real-16", "reason": "verified_media_question_mismatch_at_327_481s"})
            continue
        questions = []
        malformed_options = False
        for index, value in enumerate(row["questions"]):
            # A.Lebrun is a player's name, not an option prefix. Numeric
            # alternatives such as A.107. still carry explicit labels.
            label_pattern = r"^([A-H])[.)](?:\s+|(?=\d)|$)"
            labels = [re.match(label_pattern, option.strip()) for option in value["options"]]
            if any(labels) and any(label is None or label[1] != chr(65 + i) for i, label in enumerate(labels)):
                malformed_options = True
            options = [re.sub(label_pattern, "", option.strip()) for option in value["options"]]
            answer = str(value["answer"]).strip().upper()
            if len(answer) != 1 or answer not in "ABCDEFGH"[: len(options)] or not options:
                raise ValueError(f"Invalid reference answer for {name}/{index}")
            questions.append(
                {
                    "id": str(index),
                    "time_s": timestamp(value["time_stamp"]),
                    "question": value["question"].strip(),
                    "options": options,
                    "answer": answer,
                    "ability": value.get("required_ability", "unlabelled"),
                    "task": value["task_type"],
                }
            )
        if malformed_options:
            excluded.append({"id": f"{subset}-{number}", "reason": "inconsistent_option_labels"})
            continue
        if any(a["time_s"] > b["time_s"] for a, b in zip(questions, questions[1:])):
            excluded.append({"id": f"{subset}-{number}", "reason": "nonmonotonic_dialogue"})
            continue
        cases.append({"id": f"{subset}-{number}", "subset": subset, "number": number, "questions": questions})
    return cases, excluded


def annotations(root: Path) -> tuple[list[dict], list[dict]]:
    cases, exclusions = [], []
    for subset in ("real", "sqa"):
        path = root / "annotations" / f"{subset}.json"
        if not path.exists():
            url = f"https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/{GIT_REVISION}/src/data/questions_{subset}_stream.json"
            with request(url) as response:
                raw = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        values, rejected = normalize(json.loads(path.read_text()), subset)
        cases.extend(values)
        exclusions.extend(rejected)
    return cases, exclusions


def archive(case: dict) -> tuple[str, str]:
    count, prefix = (
        (50, "Real-Time Visual Understanding") if case["subset"] == "real" else (25, "Sequential Question Answering")
    )
    start = (case["number"] - 1) // count * count + 1
    name = f"{prefix}_{start}-{start + count - 1}.zip"
    url = f"https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/{HF_REVISION}/{urllib.parse.quote(name)}"
    return url, f"sample_{case['number']}/video.mp4"


def fetch_video(case: dict, root: Path) -> Path:
    path = root / "videos" / f"{case['id']}.mp4"
    if path.exists():
        return path
    url, entry = archive(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with RemoteFile(url) as remote, zipfile.ZipFile(remote) as zipped:
        info = zipped.getinfo(entry)
        if info.file_size > 8 * 1024**3:
            raise ValueError("Individual video exceeds the experiment download bound")
        emit("download_start", video=case["id"], bytes=info.file_size)
        remote.seek(info.header_offset)
        header = struct.unpack("<4s5H3L2H", remote.read(30))
        if header[0] != b"PK\x03\x04" or info.flag_bits & 1:
            raise ValueError("Unsupported local ZIP header")
        start = info.header_offset + 30 + header[-2] + header[-1]
        if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
            raise ValueError("Unsupported media compression")
        inflater = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
        position, checksum, attempts = start, 0, 0
        end = start + info.compress_size - 1
        # Fetch the selected compressed member in one streaming request rather
        # than issuing hundreds of separate one-megabyte HTTP requests. Resume
        # from the last consumed compressed byte without resetting inflation.
        with temporary.open("wb") as output:
            while position <= end:
                try:
                    with request(url, headers={"Range": f"bytes={position}-{end}"}) as response:
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range") != f"bytes {position}-{end}/{remote.size}"
                        ):
                            raise ValueError("Media server returned an incorrect ZIP-member range")
                        while position <= end:
                            block = response.read(min(1024 * 1024, end - position + 1))
                            if not block:
                                raise OSError("Incomplete media transfer")
                            decoded = inflater.decompress(block) if inflater is not None else block
                            output.write(decoded)
                            checksum = zlib.crc32(decoded, checksum)
                            position += len(block)
                            if output.tell() > info.file_size:
                                raise ValueError("ZIP member exceeds its declared size")
                except OSError:
                    attempts += 1
                    if attempts > 5:
                        raise
                    time.sleep(min(2**attempts, 8))
            if inflater is not None:
                tail = inflater.flush()
                output.write(tail)
                checksum = zlib.crc32(tail, checksum)
                if not inflater.eof:
                    raise ValueError("Truncated compressed video")
        if temporary.stat().st_size != info.file_size or checksum & 0xFFFFFFFF != info.CRC:
            raise ValueError("Media ZIP member failed size/CRC validation")
    temporary.replace(path)
    return path


def freeze(case: dict, root: Path) -> dict:
    metadata_path = root / "frames" / case["id"] / "frames.json"
    if metadata_path.exists():
        result = json.loads(metadata_path.read_text())
        if digest(root / result["video"]) != result["video_sha256"]:
            raise ValueError("Frozen source video changed")
        for frame in result["frames"]:
            if digest(root / frame["path"]) != frame["sha256"]:
                raise ValueError("Frozen frame changed")
        # Frames are reusable across annotation validation changes; source
        # text always comes from the currently pinned, normalized annotation.
        return {**result, **case, "questions": [q for q in case["questions"] if q["time_s"] < result["horizon_s"]]}
    video = fetch_video(case, root)
    probe = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)])
    )
    stream = next(value for value in probe["streams"] if value["codec_type"] == "video")
    duration = float(stream.get("duration", probe["format"]["duration"]))
    if not math.isfinite(duration) or duration <= 0:
        raise MediaValidationError("Invalid source duration")
    horizon = min(600.0, duration)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-y",
        "-threads",
        "2",
        "-i",
        str(video),
        "-t",
        str(horizon),
        "-an",
        "-vf",
        f"select='lt(t,{horizon})*(isnan(prev_selected_t)+gt(floor(t),floor(prev_selected_t)))',"
        "scale='min(448,iw)':'min(448,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,showinfo",
        "-fps_mode",
        "vfr",
        "-q:v",
        "3",
        str(metadata_path.parent / "%06d.jpg"),
    ]
    process = subprocess.run(command, capture_output=True, text=True, timeout=900)
    (metadata_path.parent / "decode.log").write_text(process.stderr)
    if process.returncode or re.search(
        r"(?i)(error while decoding|invalid data found|corrupt decoded frame)", process.stderr
    ):
        raise MediaValidationError("Video decoder reported corrupt input; see decode.log")
    times = [float(value) for value in re.findall(r"\bn:\s*\d+\s+pts:\s*\S+\s+pts_time:([\d.e+-]+)", process.stderr)]
    files = sorted(metadata_path.parent.glob("*.jpg"))
    if len(times) != len(files) or len(files) != math.ceil(horizon):
        raise MediaValidationError(
            f"Incomplete 1 fps coverage for {case['id']}: {len(times)} timestamps, {len(files)} images"
        )
    if any(int(value) != index for index, value in enumerate(times)):
        raise MediaValidationError("Selected frames do not cover consecutive source seconds")
    result = {
        **case,
        "video": str(video.relative_to(root)),
        "video_sha256": digest(video),
        "duration_s": duration,
        "horizon_s": horizon,
        "fps": 1,
        "max_side": 448,
        "frames": [{"time_s": t, "path": str(p.relative_to(root)), "sha256": digest(p)} for p, t in zip(files, times)],
        "questions": [q for q in case["questions"] if q["time_s"] < horizon],
        "decoder": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    }
    if not result["questions"]:
        raise MediaValidationError("No legal questions in the observed video prefix")
    write_json(metadata_path, result)
    emit("video_frozen", video=case["id"], duration_s=duration, frames=len(files), questions=len(result["questions"]))
    return result


def prepare(root: Path, stage: str, formal_size: int = 64, workers: int = 4) -> None:
    from benchmarks.qwen3_omni.history_policy.source_identity import PROTOCOL, SourceGroups

    cases, exclusions = annotations(root)
    tuning = [case for case in cases if case["number"] in CALIBRATION[case["subset"]]]
    if len(tuning) != 8:
        raise ValueError("The fixed eight-video calibration cohort is incomplete")
    remaining = [case for case in cases if case not in tuning]
    random.Random(SEED).shuffle(remaining)
    real = [case for case in remaining if case["subset"] == "real"]
    real.sort(key=lambda case: max(q["time_s"] for q in case["questions"]) < 600)
    sqa = [case for case in remaining if case["subset"] == "sqa"]
    sqa.sort(key=lambda case: case["number"] not in (16, 17, 18))
    priority_path = root / "candidate-order.json"
    if priority_path.exists():
        priority = json.loads(priority_path.read_text())
        for subset, values in (("real", real), ("sqa", sqa)):
            ranks = {video_id: i for i, video_id in enumerate(priority[subset])}
            values.sort(key=lambda case: ranks.get(case["id"], len(ranks)))
    else:
        write_json(priority_path, {"seed": SEED, "real": [c["id"] for c in real], "sqa": [c["id"] for c in sqa]})
    # These are candidates only: actual duration is checked after download.
    rejection_path = root / "media-exclusions.json"
    media_exclusions = json.loads(rejection_path.read_text()) if rejection_path.exists() else {}
    for video_id, value in media_exclusions.items():
        if digest(root / "videos" / f"{video_id}.mp4") != value["video_sha256"]:
            raise ValueError("Rejected source changed; use a new data directory")
    records, aliases = [], []
    source_groups = SourceGroups(root)
    if stage == "formal":
        for case in tuning:
            source_groups.identify(freeze(case, root))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        groups = []
        if stage != "formal":
            groups.append((tuning, 8, "calibration"))
        if stage != "calibration":
            groups.extend(((real, formal_size * 3 // 4, "formal"), (sqa, formal_size // 4, "formal")))
        for candidates, required, split in groups:
            accepted, position = 0, 0
            while accepted < required:
                batch = []
                while position < len(candidates) and len(batch) < required - accepted:
                    case = candidates[position]
                    position += 1
                    if case["id"] not in media_exclusions:
                        batch.append(case)
                if not batch:
                    raise ValueError("Insufficient valid sources for the requested cohort")
                futures = [(case, pool.submit(freeze, case, root)) for case in batch]
                for case, future in futures:
                    try:
                        record = future.result()
                    except MediaValidationError as error:
                        if split == "calibration":
                            raise
                        media_exclusions[case["id"]] = {
                            "id": case["id"],
                            "reason": str(error),
                            "video_sha256": digest(root / "videos" / f"{case['id']}.mp4"),
                            "decode_log_sha256": digest(root / "frames" / case["id"] / "decode.log"),
                        }
                        write_json(rejection_path, media_exclusions)
                        emit("media_excluded", **media_exclusions[case["id"]])
                        continue
                    record["split"] = split
                    group, matches = source_groups.identify(record)
                    record["source_group"] = group
                    if matches and split == "formal":
                        aliases.append({"id": case["id"], "reason": "overlapping_video_content", "matches": matches})
                        emit("content_excluded", video=case["id"], matches=matches)
                        continue
                    records.append(record)
                    accepted += 1
    hashes = [record["video_sha256"] for record in records]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Selected source videos are not independent (duplicate media SHA256)")
    calibration_path = root / "calibration.json"
    if stage == "formal" and calibration_path.exists():
        calibration_hashes = {case["video_sha256"] for case in json.loads(calibration_path.read_text())["cases"]}
        if set(hashes) & calibration_hashes:
            raise ValueError("Formal media overlap the calibration sources")
    if (
        stage != "calibration"
        and sum(r["duration_s"] >= 600 for r in records if r["split"] == "formal") < formal_size // 2
    ):
        raise ValueError("Formal cohort does not contain enough verified ten-minute videos")
    records.sort(key=lambda value: (value["split"], value["id"]))
    manifest = {
        "version": MANIFEST_VERSION,
        "git_revision": GIT_REVISION,
        "hf_revision": HF_REVISION,
        "seed": SEED,
        "annotation_sha256": {name: digest(root / "annotations" / f"{name}.json") for name in ("real", "sqa")},
        "exclusions": exclusions + [media_exclusions[key] for key in sorted(media_exclusions)],
        "content_exclusions": aliases,
        "source_identity": {
            "protocol": PROTOCOL,
            "original_upload_ids_available": False,
            "scope": "content overlap only; original upload IDs unavailable",
        },
        "candidate_order_sha256": digest(priority_path),
        "cases": records,
    }
    destination = root / (f"{stage}-128.json" if formal_size == 128 else f"{stage}.json")
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("Refusing to overwrite a different frozen cohort; use a new output directory")
    write_json(destination, manifest)
    emit("cohort_frozen", path=str(destination), sha256=digest(destination), videos=len(records))
    if stage == "all":
        for split in ("calibration", "formal"):
            part = {**manifest, "cases": [r for r in records if r["split"] == split]}
            if split == "calibration":
                part["content_exclusions"] = []
            target = root / (f"{split}-128.json" if formal_size == 128 and split == "formal" else f"{split}.json")
            if target.exists() and json.loads(target.read_text()) != part:
                raise ValueError("Refusing to replace an existing frozen split")
            write_json(target, part)
            emit("cohort_frozen", path=str(target), sha256=digest(target), videos=len(part["cases"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("calibration", "formal", "all"), default="calibration")
    parser.add_argument("--formal-size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.stage, args.formal_size, args.workers)


if __name__ == "__main__":
    main()
