# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read one locally selected TextEdit document. No display or input fallback."""

import argparse
import secrets
import threading
import time
from pathlib import Path

import AppKit
import ApplicationServices
import CoreMedia
import dispatch
import Foundation
import objc
import Quartz
import ScreenCaptureKit


class UnavailableError(RuntimeError):
    pass


def attr(node, name):
    err, value = ApplicationServices.AXUIElementCopyAttributeValue(node, "AX" + name, None)
    return None if err else value


def bounds(node):
    def pair(key, kind):
        value = attr(node, key)
        if value is not None:
            ok, result = ApplicationServices.AXValueGetValue(value, kind, None)
            if ok:
                return tuple(result)
        raise UnavailableError("Missing AX geometry")

    return pair("Position", ApplicationServices.kAXValueTypeCGPoint) + pair(
        "Size", ApplicationServices.kAXValueTypeCGSize
    )


def unique(items):
    items = list(items)
    if len(items) != 1:
        raise UnavailableError("Missing or ambiguous window or editor")
    return items[0]


def check_permissions():
    if not (ApplicationServices.AXIsProcessTrusted() and Quartz.CGPreflightScreenCaptureAccess()):
        raise UnavailableError("Accessibility and Screen Recording permissions required")


def matching_windows(app, document):
    windows = list(attr(app, "Windows") or ())
    main = attr(app, "MainWindow")
    if main and main not in windows:
        windows.append(main)
    return [w for w in windows if attr(w, "Document") == document]


def window_number(pid, title, rect):
    if not title:
        raise UnavailableError("Missing window title")
    windows = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionAll, 0)
    return unique(
        w["kCGWindowNumber"]
        for w in windows or ()
        if w.get("kCGWindowOwnerPID") == pid
        and w.get("kCGWindowLayer") == 0
        and w.get("kCGWindowName") == title
        and tuple(w["kCGWindowBounds"][k] for k in ("X", "Y", "Width", "Height")) == rect
    )


class Document:
    def __init__(self, path: Path):
        check_permissions()
        self.url = path.resolve(strict=True).as_uri()
        apps = AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_("com.apple.TextEdit")
        matches = []
        for running in apps:
            pid = running.processIdentifier()
            app = ApplicationServices.AXUIElementCreateApplication(pid)
            ApplicationServices.AXUIElementSetMessagingTimeout(app, 0.5)
            matches.extend((pid, app, window) for window in matching_windows(app, self.url))
        self.pid, self.app, self.window = unique(matches)
        self.number = window_number(self.pid, attr(self.window, "Title"), bounds(self.window))
        self.editor = self._editor()
        self.layout()

    def _editor(self):
        return unique(
            child
            for area in attr(self.window, "Children") or ()
            if attr(area, "Role") == "AXScrollArea"
            for child in attr(area, "Children") or ()
            if attr(child, "Role") == "AXTextArea" and attr(child, "Subrole") != "AXSecureTextField"
        )

    def layout(self):
        check_permissions()
        rect = bounds(self.window)
        if (
            attr(self.window, "Document") != self.url
            or window_number(self.pid, attr(self.window, "Title"), rect) != self.number
            or attr(self.window, "Minimized")
            or attr(self.window, "Sheets")
            or self._editor() != self.editor
        ):
            raise UnavailableError("Selected document changed")
        return rect, bounds(self.editor)

    def focused(self):
        return bool(
            attr(self.app, "Frontmost")
            and attr(self.app, "FocusedWindow") == self.window
            and attr(self.app, "FocusedUIElement") == self.editor
        )


def wait_for(start):
    done = threading.Event()
    result = []

    def complete(*args):
        result.extend(args)
        done.set()

    start(complete)
    if not done.wait(5) or result[-1] is not None:
        raise UnavailableError("ScreenCaptureKit request failed or timed out")
    return result[0]


def sample_frame(sample):
    pixels = CoreMedia.CMSampleBufferGetImageBuffer(sample)
    pts = CoreMedia.CMSampleBufferGetPresentationTimeStamp(sample)
    if pixels is None or pts.timescale <= 0 or pts.value <= 0:
        return None
    return pts.value * 1_000_000_000 // pts.timescale, pixels


class WindowFrames(
    Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamOutput"), objc.protocolNamed("SCStreamDelegate")]
):
    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, kind):
        if kind != ScreenCaptureKit.SCStreamOutputTypeScreen:
            return
        info = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample, False)
        if not info or info[0].get(ScreenCaptureKit.SCStreamFrameInfoStatus) != ScreenCaptureKit.SCFrameStatusComplete:
            return
        frame = sample_frame(sample)
        if frame is not None:
            self.publish(frame)

    @objc.python_method
    def publish(self, frame):
        with self.lock:
            if self.active and (self.latest is None or frame[0] > self.latest[0]):
                self.latest = frame
                self.ready.set()
            return self.latest

    def stream_didStopWithError_(self, stream, error):
        self.invalidate()

    @objc.python_method
    def invalidate(self):
        with self.lock:
            self.active = False
            self.latest = None
            self.ready.set()


class Capture:
    def __init__(self, target, rect):
        content = wait_for(ScreenCaptureKit.SCShareableContent.getShareableContentWithCompletionHandler_)
        window = unique(
            w
            for w in content.windows()
            if w.windowID() == target.number and w.owningApplication().processID() == target.pid
        )
        only = ScreenCaptureKit.SCContentFilter.alloc().initWithDesktopIndependentWindow_(window)
        self.scale = only.pointPixelScale()
        cfg = ScreenCaptureKit.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(round(rect[2] * self.scale))
        cfg.setHeight_(round(rect[3] * self.scale))
        cfg.setShowsCursor_(False)
        cfg.setIgnoreShadowsSingleWindow_(True)
        cfg.setIncludeChildWindows_(False)
        cfg.setQueueDepth_(3)
        cfg.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        cfg.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 15))
        out = self.output = WindowFrames.alloc().init()
        out.lock = threading.Lock()
        out.ready = threading.Event()
        out.latest = None
        out.active = True
        self.filter, self.config = only, cfg
        self.queue = dispatch.dispatch_queue_create(b"vlive.window", None)
        self.stream = ScreenCaptureKit.SCStream.alloc().initWithFilter_configuration_delegate_(only, cfg, out)
        ok, _ = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            out, ScreenCaptureKit.SCStreamOutputTypeScreen, self.queue, None
        )
        if not ok:
            raise UnavailableError("Cannot attach window stream")
        try:
            wait_for(self.stream.startCaptureWithCompletionHandler_)
        except BaseException:
            self.close()
            raise

    def close(self):
        running = self.output.active
        self.output.invalidate()
        try:
            if running:
                wait_for(self.stream.stopCaptureWithCompletionHandler_)
        finally:
            self.stream.removeStreamOutput_type_error_(self.output, ScreenCaptureKit.SCStreamOutputTypeScreen, None)

    def frame(self, after_ns):
        self.output.ready.wait(3)
        with self.output.lock:
            if self.output.latest is None:
                raise UnavailableError("No complete window frame")
            frame = self.output.latest
        if frame[0] > after_ns:
            return frame
        capture = ScreenCaptureKit.SCScreenshotManager.captureSampleBufferWithFilter_configuration_completionHandler_
        sample = wait_for(lambda done: capture(self.filter, self.config, done))
        fresh = sample_frame(sample) if sample is not None else None
        if not fresh or fresh[0] <= after_ns:
            raise UnavailableError("No fresh single-window sample")
        latest = self.output.publish(fresh)
        if latest is None:
            raise UnavailableError("Capture stopped")
        return latest


def picture(context, pixels, expected_size):
    image = Quartz.CIImage.imageWithCVPixelBuffer_(pixels)
    if tuple(image.extent().size) != expected_size:
        raise UnavailableError("Frame size changed")
    data = context.PNGRepresentationOfImage_format_colorSpace_options_(
        image, Quartz.kCIFormatRGBA8, Quartz.CGColorSpaceCreateDeviceRGB(), {}
    )
    if not data:
        raise UnavailableError("Cannot encode frame")
    return "data:image/png;base64," + str(data.base64EncodedStringWithOptions_(0))


class Observer:
    """Local selection is the only authority. Web requests cannot change the target."""

    def __init__(self, path: Path):
        self.target = Document(path)
        self.context = Quartz.CIContext.contextWithOptions_(None)
        self.capture = None
        self.layout = None
        self.generation = 0
        self.window_id = secrets.token_urlsafe(16)
        self.opened = False
        self._stopped = threading.Event()
        self._capture_lock = threading.RLock()
        self._revision = 0
        self._barrier_ns = 0
        self._encoded = None

    @property
    def revoked(self):
        return self._stopped.is_set()

    def stop(self):
        self._stopped.set()

    def advance_turn(self):
        self._barrier_ns = time.monotonic_ns()
        self._revision += 1
        return self._revision

    def revoke(self):
        self.stop()
        with self._capture_lock, objc.autorelease_pool():
            capture, self.capture = self.capture, None
            self._encoded = None
            if capture:
                capture.close()

    def call(self, method, arg=None):
        if method == "close":
            self.revoke()
            return {}
        if method == "act":
            return {
                "status": "blocked",
                "reason": "read_only",
                "result": "nothing was done: read-only session",
                "over": self.revoked,
            }
        if method == "open" and not self.opened and not self.revoked:
            self.opened = True
            return {"read_only": True}
        if method == "look":
            return self.look()
        raise ValueError("Closed or invalid session")

    def look(self, after_ns=0):
        with self._capture_lock, objc.autorelease_pool():
            if self.revoked or not self.opened:
                raise ValueError("Closed or invalid session")
            revision = self._revision
            try:
                sample = self._look(max(after_ns, self._barrier_ns))
            except (UnavailableError, objc.error) as exc:
                self.revoke()
                raise ValueError(str(exc)) from exc
            if self.revoked or revision != self._revision:
                raise ValueError("Observation invalidated")
            return {**sample, "task_revision": revision}

    def _look(self, after_ns):
        layout = self.target.layout()
        (x, y, width, height), (left, top, w, h) = layout
        if self.layout != layout:
            if self.capture:
                previous, self.capture = self.capture, None
                previous.close()
            self.capture = Capture(self.target, layout[0])
            self.layout = layout
            self.generation += 1
            self._encoded = None
        if self.revoked:
            raise UnavailableError("Capture stopped")
        stamp, pixels = self.capture.frame(after_ns)
        scale = self.capture.scale
        if self.revoked:
            raise UnavailableError("Capture stopped")
        if self._encoded is None or self._encoded[0] != stamp:
            self._encoded = stamp, picture(self.context, pixels, (round(width * scale), round(height * scale)))
        _, image = self._encoded
        if self.target.layout() != layout or not self.capture.output.active:
            raise UnavailableError("Window changed during capture")
        x0, y0 = max(0, left - x), max(0, top - y)
        x1, y1 = min(width, left + w - x), min(height, top + h - y)
        if x1 <= x0 or y1 <= y0:
            raise UnavailableError("Editor outside window")
        control = dict(
            n=1,
            tag="A",
            kind="text field",
            name="Document",
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            w=x1 - x0,
            h=y1 - y0,
            isFocused=self.target.focused(),
            value="",
            now="",
            of="",
            place="",
            out="",
        )
        return dict(
            picture=image,
            scale=scale,
            part=dict(x=0, y=0, width=width, height=height),
            controls=[control],
            observation_id=secrets.token_urlsafe(20),
            captured_at_ns=str(stamp),
            window_id=self.window_id,
            window_generation=self.generation,
        )


def main():
    parser = argparse.ArgumentParser(description="Observe one open TextEdit document until Ctrl-C")
    parser.add_argument("document", type=Path)
    args = parser.parse_args()
    observer = Observer(args.document)
    try:
        observer.call("open")
        while True:
            sample = observer.call("look")
            print(sample["captured_at_ns"], sample["part"], "scale", sample["scale"], flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        observer.revoke()


if __name__ == "__main__":
    main()
