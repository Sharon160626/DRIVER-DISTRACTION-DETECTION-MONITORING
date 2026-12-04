import contextlib
import io
import unittest
from unittest.mock import patch

import test_face_monitor as monitor


class AlarmQueueTests(unittest.TestCase):
    def setUp(self):
        with monitor.alarm_lock:
            monitor.alarm_queue.clear()
            monitor.last_alarm_time = 0.0
            monitor.alarm_active = False
            monitor.alarm_worker_active = False

    def tearDown(self):
        with monitor.alarm_lock:
            monitor.alarm_queue.clear()
            monitor.last_alarm_time = 0.0
            monitor.alarm_active = False
            monitor.alarm_worker_active = False

    def test_alarm_during_cooldown_is_queued_and_played(self):
        workers = []

        class DeferredThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                workers.append(self)

        with patch.object(monitor.threading, "Thread", DeferredThread):
            self.assertTrue(monitor.play_alarm("PHONE RISK"))
            self.assertTrue(monitor.play_alarm("DRIVER RISK"))

        self.assertEqual(len(workers), 1)

        clock = [100.0]
        output = io.StringIO()
        with (
            patch.object(monitor.time, "time", side_effect=lambda: clock[0]),
            patch.object(
                monitor.time,
                "sleep",
                side_effect=lambda seconds: clock.__setitem__(
                    0, clock[0] + seconds
                ),
            ),
            patch.object(monitor.winsound, "Beep") as beep,
            contextlib.redirect_stdout(output),
        ):
            monitor.last_alarm_time = 99.0
            workers[0].target()

        self.assertEqual(beep.call_count, 6)
        self.assertLess(
            output.getvalue().index("[ALARM] PHONE RISK"),
            output.getvalue().index("[ALARM] DRIVER RISK"),
        )
        self.assertFalse(monitor.alarm_worker_active)
        self.assertEqual(len(monitor.alarm_queue), 0)


if __name__ == "__main__":
    unittest.main()
