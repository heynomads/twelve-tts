# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Twelve: long-form speech in any voice. Built on MOSS-TTS Local v1.5 (OpenMOSS, Apache-2.0).

    from twelve import Twelve
    tts = Twelve()
    tts.speak("Hello there.", voice="me.wav").save("hello.wav")
"""
__version__ = "0.1.1"


def __getattr__(name):            # keep `import twelve` light: torch loads only when the engine is used
    if name in ("Twelve", "Result"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)


__all__ = ["Twelve", "Result", "__version__"]
