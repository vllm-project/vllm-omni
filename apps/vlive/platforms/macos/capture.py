# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Main display capture and bounded PCM delivery. No media is persisted."""

import asyncio
import threading
import time
from contextlib import asynccontextmanager

import AVFoundation
import CoreMedia
import dispatch
import Foundation
import objc
import Quartz
import ScreenCaptureKit
import sounddevice

from apps.vlive.client.failures import CaptureError
from apps.vlive.core.audio.pcm import PACKET_BYTES, SAMPLE_RATE, SAMPLES


async def completion(start):
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def done(value, error):
        def resolve():
            if future.done():
                return
            if error or value is None:
                future.set_exception(CaptureError("ScreenCaptureKit"))
            else:
                future.set_result(value)

        if not loop.is_closed():
            loop.call_soon_threadsafe(resolve)

    start(done)
    return await asyncio.wait_for(future, 8)


def authorized(control):
    from ApplicationServices import AXIsProcessTrusted

    return (
        Quartz.CGPreflightScreenCaptureAccess()
        and AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio)
        == AVFoundation.AVAuthorizationStatusAuthorized
        and (not control or (AXIsProcessTrusted() and Quartz.CGPreflightPostEventAccess()))
    )


def request_permissions(control):
    from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

    if not Quartz.CGPreflightScreenCaptureAccess():
        Quartz.CGRequestScreenCaptureAccess()
    if (
        AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio)
        == AVFoundation.AVAuthorizationStatusNotDetermined
    ):
        AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVFoundation.AVMediaTypeAudio, lambda allowed: None
        )
    if control:
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        if not Quartz.CGPreflightPostEventAccess():
            Quartz.CGRequestPostEventAccess()


def encode(image, budget):
    with objc.autorelease_pool():
        for quality in (0.82, 0.62, 0.42, 0.24):
            data = Foundation.NSMutableData.data()
            out = Quartz.CGImageDestinationCreateWithData(data, "public.jpeg", 1, None)
            Quartz.CGImageDestinationAddImage(out, image, {Quartz.kCGImageDestinationLossyCompressionQuality: quality})
            if Quartz.CGImageDestinationFinalize(out) and len(data) <= budget:
                return bytes(data)
    return None


class StreamOutput(
    Foundation.NSObject, protocols=[objc.protocolNamed("SCStreamOutput"), objc.protocolNamed("SCStreamDelegate")]
):
    """Keep only the newest complete IOSurface, even when encoding falls behind."""

    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, kind):
        if kind != ScreenCaptureKit.SCStreamOutputTypeScreen or not self.active:
            return
        try:
            attachments = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample, False)
            if (
                not attachments
                or attachments[0].get(ScreenCaptureKit.SCStreamFrameInfoStatus)
                != ScreenCaptureKit.SCFrameStatusComplete
            ):
                return
            pixels = CoreMedia.CMSampleBufferGetImageBuffer(sample)
            if pixels is None:
                return

            pts = CoreMedia.CMSampleBufferGetPresentationTimeStamp(sample)
            if pts.timescale <= 0 or pts.value <= 0:
                return
            stamp = pts.value * 1_000_000_000 // pts.timescale
            if stamp > time.monotonic_ns() or stamp <= self.last:
                return
            self.last = stamp
            with self.lock:
                if not self.active:
                    return
                self.latest = (stamp, pixels)
                if not self.notified:
                    self.notified = True
                    self.loop.call_soon_threadsafe(self.ready.set)
        except Exception as exc:
            self.fail(exc)

    def stream_didStopWithError_(self, stream, error):
        self.fail(CaptureError("Display stream stopped"))

    @objc.python_method
    def fail(self, exc):
        if self.active and not self.loop.is_closed():
            self.error = exc
            self.loop.call_soon_threadsafe(self.ready.set)


async def stream_command(command):
    loop = asyncio.get_running_loop()
    done = loop.create_future()

    def finish(error):
        if not done.done():
            done.set_result(error)

    def callback(error):
        if not loop.is_closed():
            loop.call_soon_threadsafe(finish, error)

    command(callback)
    if await asyncio.wait_for(done, 8) is not None:
        raise CaptureError("ScreenCaptureKit command failed")


def encode_pixels(context, pixels, budget):
    with objc.autorelease_pool():
        image = Quartz.CIImage.imageWithCVPixelBuffer_(pixels)
        cg = context.createCGImage_fromRect_(image, image.extent())
        return encode(cg, budget)


class Screen:
    async def open(self):
        self.display = Quartz.CGMainDisplayID()
        self.bounds = Quartz.CGDisplayBounds(self.display)
        content = await completion(ScreenCaptureKit.SCShareableContent.getShareableContentWithCompletionHandler_)
        display = next(d for d in content.displays() if d.displayID() == self.display)
        self.filter = ScreenCaptureKit.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        self.filter.setIncludeMenuBar_(True)
        self.config = ScreenCaptureKit.SCStreamConfiguration.alloc().init()
        size = self.bounds.size
        scale = min(1, 896 / max(size.width, size.height))
        self.config.setWidth_(round(size.width * scale))
        self.config.setHeight_(round(size.height * scale))
        self.config.setShowsCursor_(True)
        self.config.setPreservesAspectRatio_(True)

        self.config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        self.config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 15))
        self.config.setQueueDepth_(4)
        self.context = Quartz.CIContext.contextWithOptions_(None)
        output = self.output = StreamOutput.alloc().init()
        output.lock = threading.Lock()
        output.loop = asyncio.get_running_loop()
        output.ready = asyncio.Event()
        output.latest = output.error = None
        output.last = 0
        output.notified = False
        output.active = True
        self.queue = dispatch.dispatch_queue_create(b"org.vllm.vlive.display", None)
        self.stream = ScreenCaptureKit.SCStream.alloc().initWithFilter_configuration_delegate_(
            self.filter, self.config, output
        )
        ok, _ = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            output, ScreenCaptureKit.SCStreamOutputTypeScreen, self.queue, None
        )
        if not ok:
            raise CaptureError("Cannot attach display stream")
        try:
            await stream_command(self.stream.startCaptureWithCompletionHandler_)
        except BaseException:
            await self.close()
            raise

    async def close(self):
        with self.output.lock:
            self.output.active = False
        try:
            await stream_command(self.stream.stopCaptureWithCompletionHandler_)
        finally:
            self.stream.removeStreamOutput_type_error_(self.output, ScreenCaptureKit.SCStreamOutputTypeScreen, None)
            self.output.latest = None

    async def capture_still(self):
        # Timestamp the request, never the callback. A grant revoked during
        # capture must invalidate this sample even if the callback arrives later.
        stamp = time.monotonic_ns()
        image = await completion(
            lambda done: ScreenCaptureKit.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
                self.filter, self.config, done
            )
        )
        self.check_display()
        return stamp, await asyncio.to_thread(encode, image, 96000)

    async def sample(self, gateway):
        out = self.output
        while True:
            await out.ready.wait()
            out.ready.clear()
            with out.lock:
                out.notified = False
                if out.error:
                    raise out.error
                pair, out.latest = out.latest, None
            if pair is not None:
                break
        self.check_display()
        stamp, pixels = pair
        return stamp, await asyncio.to_thread(encode_pixels, self.context, pixels, 96000 if gateway else 750000)

    def check_display(self):
        if self.display != Quartz.CGMainDisplayID() or self.bounds != Quartz.CGDisplayBounds(self.display):
            raise CaptureError("Display changed")


@asynccontextmanager
async def microphone():
    loop = asyncio.get_running_loop()
    packets = asyncio.Queue(maxsize=100)
    overflow = False

    def deliver(data, stamp):
        nonlocal overflow
        if packets.full() or len(data) != PACKET_BYTES:
            overflow = True
        else:
            packets.put_nowait((stamp, data))

    def callback(data, frames, timing, status):
        stamp = time.monotonic_ns() - int(max(0, timing.currentTime - timing.inputBufferAdcTime) * 1e9)
        loop.call_soon_threadsafe(deliver, b"" if status else bytes(data), stamp)

    async def get():
        item = await asyncio.wait_for(packets.get(), 2)
        if overflow or time.monotonic_ns() - item[0] > 2_000_000_000:
            raise CaptureError("Audio backlog")
        return item

    with sounddevice.RawInputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=SAMPLES, callback=callback
    ):
        yield get, packets
