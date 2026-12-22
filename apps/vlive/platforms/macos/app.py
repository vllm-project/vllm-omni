# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AppKit entry point. No permission prompt, capture or network session until a click."""

import asyncio
import os
import sys
import time
from uuid import uuid4

import AppKit
import ApplicationServices
import objc

from apps.vlive.client.failures import report_failure, retryable
from apps.vlive.client.records import LOGS, Records, private, trace
from apps.vlive.client.session import Session
from apps.vlive.client.transport import Endpoint

from . import capture, desktop, observation


class Mac:
    screen = capture.Screen
    microphone = staticmethod(capture.microphone)
    focus = staticmethod(observation.focus)
    snapshot = staticmethod(observation.snapshot)
    validate_edit = staticmethod(observation.validate_edit)

    def __init__(self, stop):
        self.stop = stop

    def monitor(self, takeover):
        return desktop.monitor(takeover, lambda: self.stop("Stopped by double Escape."))

    async def execute(self, action, target, gateway, valid):
        try:
            return await desktop.execute(action, target, gateway, valid)
        except desktop.ManualActionError:
            self.stop("Stopped before a sensitive action. Review and finish it yourself.")
            raise asyncio.CancelledError from None


def endpoints():
    def setting(key, default=None):
        return os.getenv(key) or AppKit.NSUserDefaults.standardUserDefaults().stringForKey_(key) or default

    solo = setting("VLIVE_SOLO_PORT")
    native = setting("VLIVE_DECLARED_PORT")
    stream = setting("VLIVE_STREAM_PORT")
    if stream:
        yield Endpoint("Native audio/video · Duplex · Read only", int(stream), False, observe_only=True)
    if solo or not (native or stream):
        yield Endpoint(setting("VLIVE_MODEL_LABEL", "Single-model gateway"), int(solo or 18602), True)
    if native:
        yield Endpoint(
            "Native tools · Duplex",
            int(native),
            False,
        )


class VLivePanel(AppKit.NSObject):
    def applicationDidFinishLaunching_(self, notification):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.job = self.session = None
        self.closing = False
        self.options = list(endpoints())
        style = (
            AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskMiniaturizable
        )
        self.window = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (480, 304)),
            style | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        self.window.setReleasedWhenClosed_(False)
        self.window.setHidesOnDeactivate_(False)
        self.window.setLevel_(AppKit.NSFloatingWindowLevel)
        self.window.setDelegate_(self)
        info = AppKit.NSBundle.mainBundle().infoDictionary() or {}
        version = str(info.get("CFBundleShortVersionString", "dev"))
        build = str(info.get("CFBundleVersion", "dev"))
        self.window.setTitle_(f"vLive {version} ({build})")
        self.window.center()
        view = self.window.contentView()

        def add(widget, x, y, w, h):
            widget.setFrame_(((x, y), (w, h)))
            view.addSubview_(widget)
            return widget

        self.selector = add(
            AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(((0, 0), (1, 1)), False), 16, 250, 448, 32
        )
        self.selector.addItemsWithTitles_([e.label for e in self.options])
        self.status = add(
            AppKit.NSTextField.wrappingLabelWithString_(
                "Starting shares the main display and microphone. Control mode lets the model operate your desktop."
            ),
            20,
            189,
            440,
            52,
        )
        self.reply = add(AppKit.NSTextField.wrappingLabelWithString_(""), 20, 81, 440, 104)
        self.meter = add(AppKit.NSTextField.labelWithString_("Disconnected"), 20, 54, 440, 22)
        self.buttons = []
        for i, (title, selector) in enumerate(
            (("Read-only chat", "preview:"), ("Chat and control", "control:"), ("Stop", "stop:"))
        ):
            self.buttons.append(
                add(AppKit.NSButton.buttonWithTitle_target_action_(title, self, selector), 16 + 150 * i, 12, 146, 34)
            )
        self.buttons[2].setKeyEquivalent_("\x1b")
        self.selector.setTarget_(self)
        self.selector.setAction_("endpointChanged:")
        self.endpointChanged_(self.selector)
        self.window.orderFrontRegardless()
        self.timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.005, self, "tick:", None, True
        )
        AppKit.NSRunLoop.mainRunLoop().addTimer_forMode_(self.timer, AppKit.NSRunLoopCommonModes)
        self.updated = 0
        trace(
            "idle",
            version=version,
            build=build,
            desktop=True,
            input_allowed=bool(ApplicationServices.AXIsProcessTrusted()),
        )

    def endpointChanged_(self, sender):
        self.buttons[1].setEnabled_(not self.options[sender.indexOfSelectedItem()].observe_only)

    def preview_(self, sender):
        self.start(False)

    def control_(self, sender):
        self.start(True)

    @objc.python_method
    def start(self, control):
        if self.job or self.closing:
            return
        if not capture.authorized(control):
            capture.request_permissions(control)
            self.status.setStringValue_(
                "Allow screen recording, microphone and required Accessibility "
                "access in System Settings before starting."
            )
            return
        endpoint = self.options[self.selector.indexOfSelectedItem()]
        for item in [self.selector, *self.buttons[:2]]:
            item.setEnabled_(False)
        self.reply.setStringValue_("")
        self.job = self.loop.create_task(self.listen(endpoint, control))

    @objc.python_method
    async def listen(self, endpoint, control):
        delay = 1
        previous = None
        defaults = AppKit.NSUserDefaults.standardUserDefaults()
        log = endpoint.gateway and defaults.boolForKey_("VLIVE_TRANSCRIPT_LOG")
        memory = control and log and defaults.boolForKey_("VLIVE_TASK_MEMORY")
        while True:
            self.status.setStringValue_("Connecting · " + endpoint.label)
            began = time.monotonic()
            try:
                if not capture.authorized(control):
                    raise PermissionError
                records = Records(endpoint.port, log, memory)
                self.session = Session(
                    endpoint, control, records, Mac(self.safety_stop), self.reply.setStringValue_, previous
                )
                await self.session.run()
            except Exception as exc:
                failure = report_failure(exc)
                previous = self.session.wire.ticket if self.session and endpoint.gateway else None
                self.session = None
                if not retryable(exc):
                    reason = "Check permissions" if isinstance(failure, PermissionError) else "Session stopped"
                    self.status.setStringValue_(f"{reason} · {type(failure).__name__}")
                    return
                if time.monotonic() - began > 30:
                    delay = 1
                self.status.setStringValue_(
                    f"Connection or device unavailable. Retrying in {delay}s · {type(failure).__name__}"
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 15)

    @objc.python_method
    def safety_stop(self, message):
        self.stop_(None)
        self.reply.setStringValue_(message)

    def stop_(self, sender):
        if self.session:
            self.session.stop()
        if self.job and not self.job.cancelling():
            self.job.cancel()
        self.status.setStringValue_("Stopped")
        self.reply.setStringValue_("")

    def tick_(self, timer):
        if self.loop.is_running():
            return

        deadline = time.monotonic() + 0.002
        for _ in range(6):
            self.loop.call_soon(self.loop.stop)
            self.loop.run_forever()
            if time.monotonic() >= deadline:
                break
        if self.job and self.job.done():
            if not self.job.cancelled() and self.job.exception():
                report_failure(self.job.exception())
            self.job = self.session = None
            self.meter.setStringValue_("Disconnected")
            for item in [self.selector, *self.buttons[:2]]:
                item.setEnabled_(True)
            self.endpointChanged_(self.selector)
        if self.closing and not self.job:
            self.timer.invalidate()
            AppKit.NSApplication.sharedApplication().replyToApplicationShouldTerminate_(True)
        if self.session and not self.session.stopping and self.session.media and time.monotonic() - self.updated > 0.5:
            self.updated = time.monotonic()
            m = self.session.media
            self.status.setStringValue_(
                ("Control" if self.session.gate.enabled else "Read only")
                + " · "
                + self.session.endpoint.label
                + " · Sharing main display and microphone"
            )
            self.meter.setStringValue_(
                f"Level {m.level:.0f}    Audio packets {m.audio}    Frames {m.frames}    Posted {m.gate.post_count}"
            )

    def windowWillClose_(self, notification):
        AppKit.NSApplication.sharedApplication().terminate_(self)

    def applicationShouldTerminate_(self, sender):
        if not self.job:
            return AppKit.NSTerminateNow
        self.closing = True
        self.stop_(None)
        return AppKit.NSTerminateLater


def main():
    os.umask(0o077)
    if sys.stdout is None and not os.path.samefile("/dev/null", 1):
        sys.stdout = os.fdopen(os.dup(1), "w", buffering=1)
    if sys.stdout is None or os.path.samefile("/dev/null", 1):
        sys.stdout = (private(LOGS) / ("trace-" + uuid4().hex + ".jsonl")).open("x")
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
    panel = VLivePanel.alloc().init()
    app.setDelegate_(panel)
    app.run()
