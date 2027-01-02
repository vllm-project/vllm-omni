# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import AppKit
import objc
from Foundation import NSDate, NSNotificationCenter

from .executor import Field


class OrderForm:
    def __init__(self) -> None:
        app = AppKit.NSApplication.sharedApplication()
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
        app.finishLaunching()
        style = (
            AppKit.NSWindowStyleMaskTitled
            | AppKit.NSWindowStyleMaskClosable
            | AppKit.NSWindowStyleMaskNonactivatingPanel
        )
        window = self.window = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (480, 196)), style, AppKit.NSBackingStoreBuffered, False
        )
        window.setTitle_("vLive · Test order · Click here to take over")
        window.setHidesOnDeactivate_(False)
        window.setReleasedWhenClosed_(False)
        window.setBecomesKeyOnlyIfNeeded_(True)
        self.view = window.contentView()
        self.inputs = {}
        for name, y in (("Name", 119), ("City", 61)):
            label = AppKit.NSTextField.labelWithString_(name)
            label.setFrame_(((24, y + 4), (80, 22)))
            self.view.addSubview_(label)
            field = AppKit.NSTextField.alloc().initWithFrame_(((110, y), (342, 28)))
            field.setPlaceholderString_(name)
            self.view.addSubview_(field)
            self.inputs[name] = field
        window.center()
        window.orderFrontRegardless()
        self.allowed = True
        self.observer = NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
            AppKit.NSWindowDidResignKeyNotification, window, None, self._lost_focus
        )

    def _lost_focus(self, notification) -> None:
        self.allowed = False

    def close(self) -> None:
        NSNotificationCenter.defaultCenter().removeObserver_(self.observer)
        self.window.close()

    def poll_control(self) -> bool:
        app = AppKit.NSApp()
        with objc.autorelease_pool():
            while event := app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                AppKit.NSEventMaskAny, NSDate.distantPast(), AppKit.NSDefaultRunLoopMode, True
            ):
                if event.type() in (
                    AppKit.NSEventTypeKeyDown,
                    AppKit.NSEventTypeLeftMouseDown,
                    AppKit.NSEventTypeRightMouseDown,
                    AppKit.NSEventTypeOtherMouseDown,
                ):
                    self.allowed = False
                app.sendEvent_(event)
            return self.allowed and self.window.isVisible()

    def fields(self) -> tuple[Field, ...]:
        items = []
        for name, field in self.inputs.items():
            rect = field.frame()
            items.append(
                Field(
                    name,
                    str(field.stringValue()),
                    self.window.firstResponder() == field or field.currentEditor() is not None,
                    AppKit.NSMidX(rect),
                    self.view.bounds().size.height - AppKit.NSMidY(rect),
                    rect.size.width,
                    rect.size.height,
                )
            )
        return tuple(items)

    def capture(self) -> tuple[str, int, int, float]:
        with objc.autorelease_pool():
            rect = self.view.bounds()
            self.view.displayIfNeeded()
            rep = self.view.bitmapImageRepForCachingDisplayInRect_(rect)
            self.view.cacheDisplayInRect_toBitmapImageRep_(rect, rep)
            data = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})
            picture = "data:image/png;base64," + data.base64EncodedStringWithOptions_(0)
            return str(picture), int(rect.size.width), int(rect.size.height), rep.pixelsWide() / rect.size.width

    def apply(self, index: int, text: str | None) -> None:
        field = list(self.inputs.values())[index]
        self.window.makeFirstResponder_(field)
        if text is not None:
            field.setStringValue_(text)
            if editor := field.currentEditor():
                editor.setString_(text)
