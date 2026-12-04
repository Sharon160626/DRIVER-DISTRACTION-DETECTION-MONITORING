import unittest
from urllib.request import urlopen

import numpy as np

from web_dashboard import DashboardServer


class DashboardServerTests(unittest.TestCase):
    def test_serves_dashboard_page_and_live_frame(self):
        server = DashboardServer(port=0)
        server.publish(np.zeros((24, 32, 3), dtype=np.uint8))
        server.start()

        try:
            with urlopen(server.url, timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"AI Driver Monitoring", response.read())

            with urlopen(
                f"{server.url}/video_feed",
                timeout=3,
            ) as response:
                self.assertIn(
                    "multipart/x-mixed-replace",
                    response.headers["Content-Type"],
                )
                self.assertEqual(response.readline(), b"--frame\r\n")
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
