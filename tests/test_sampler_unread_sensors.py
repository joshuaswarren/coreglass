"""A power or temperature sensor that refuses a read has no value in that sample. It did not read 0 W or 0 degrees.

amdgpu refuses its hwmon reads while the card is suspended (EPERM) or in a reset (EBUSY), and an SMC read can fail.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import ingest, remote, sampler

SYSTEM, HEATPIPE, EDGE = "Total System Power", "Heatpipe Power", "edge"
SAMPLES = 12
REFUSED = {2, 4, 6, 8, 10, 12}


class Done(Exception):
    """The recording has all its samples."""


class Clock:
    """`time` for the sampler loop: a sleep moves the clock, then sets the sensors for the sample that follows."""

    def __init__(self, tick):
        self.now, self.count, self.tick = 100.0, 0, tick

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        if self.count == SAMPLES:
            raise Done
        self.count += 1
        self.now += seconds
        self.tick(self.count)


class UnreadSensors(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)

    def record(self, microwatts="10000000", refused=REFUSED):
        """The lines the sampler prints at 1 Hz, with t = 1, 2, 3, ... and no reading at each t in `refused`."""
        power, temp = self.dir / "power1_input", self.dir / "temp1_input"

        def tick(second):
            power.write_text(microwatts)
            temp.write_text("45000")
            if second in refused:  # a file that is gone fails like a refused read does: with an OSError
                power.unlink()
                temp.unlink()

        rails = {("w", SYSTEM): str(power), ("w", HEATPIPE): str(power), ("c", EDGE): str(temp)}
        out = io.StringIO()
        with mock.patch.multiple(sampler, time=Clock(tick), hwmon=lambda: rails, clusters=list, engines=dict,
                                 nvidia_gpus=dict, nvidia_refresher=lambda: ({}, None),
                                 darwin_gpu_refresher=lambda model="": ({}, None)), \
                mock.patch.object(sys, "argv", ["sampler", "--hz", "1"]), \
                contextlib.redirect_stdout(out), self.assertRaises(Done):
            sampler.main()
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def capture(self):
        """A capture of those lines: idle up to t = 6, then one LLM step at 20 tok/s."""
        path = self.dir / "cap.jsonl"
        tokens = {"tokens": {"label": "LLM", "t": [6.5, 7.5, 8.5, 9.5, 10.5, 11.5]}}
        path.write_text("\n".join(json.dumps(line) for line in [*self.record(), tokens]))
        path.with_suffix(".run.json").write_text(json.dumps({"steps": [
            {"label": "LLM", "t_start": 6.0, "t_end": 12.0, "result": {"decode_tok_s": 20.0, "gen_tokens": 6}}]}))
        return path

    def test_a_refused_read_is_left_out_of_the_sample(self):
        samples = self.record()[1:]
        self.assertEqual([s["t"] for s in samples], [float(t) for t in range(1, SAMPLES + 1)])
        read = {SYSTEM: 10.0, HEATPIPE: 10.0}
        self.assertEqual([s["w"] for s in samples], [{} if s["t"] in REFUSED else read for s in samples])
        self.assertEqual([s["c"] for s in samples], [{} if s["t"] in REFUSED else {EDGE: 45.0} for s in samples])

    def test_a_sensor_that_reads_zero_keeps_its_zero(self):
        samples = self.record(microwatts="0", refused=())[1:]
        self.assertEqual([s["w"] for s in samples], [{SYSTEM: 0.0, HEATPIPE: 0.0}] * SAMPLES)

    def test_energy_per_token_uses_only_the_power_that_was_read(self):
        result = remote.phases(self.capture())["results"][0]
        self.assertEqual((result["decode_samples"], result["system_w"], result["j_per_token"]), (4, 10.0, 0.5))

    def test_idle_power_uses_only_the_power_that_was_read(self):
        idle = remote.phases(self.capture())["phases"][0]
        self.assertEqual((idle["phase"], idle["n"], idle["heatpipe_w"]), ("idle", 4, 10.0))

    def test_an_absent_reading_is_not_zero_watts_in_a_phase(self):
        # What a capture holds once the sampler leaves the reading out.
        path = self.capture()
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        for line in lines:
            if line.get("t") in REFUSED:
                line["w"] = {}
        path.write_text("\n".join(json.dumps(line) for line in lines))
        self.assertEqual(remote.phases(path)["phases"][0]["heatpipe_w"], 10.0)

    def test_the_power_series_of_a_frame_holds_only_readings(self):
        bundle = ingest.capture(self.capture())
        self.assertEqual([p["label"].split(" · ")[0] for p in bundle["power"]], [HEATPIPE, SYSTEM])
        for power in bundle["power"]:
            self.assertEqual(power["series"], [[t, 10.0] for t in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)])
        self.assertEqual(bundle["capture"]["stats"]["rails"], {HEATPIPE: 10.0, SYSTEM: 10.0})
        self.assertEqual(bundle["capture"]["stats"]["temp_max"], 45.0)


if __name__ == "__main__":
    unittest.main()
