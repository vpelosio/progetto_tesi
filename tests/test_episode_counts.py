import shutil
import unittest
import xml.etree.ElementTree as ET
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from algo_registry import build_stl2_spec
from experiment_common import _run_episode_worker
from sim_config import CONFIG_4WAY_160M
from sumo_sim import SumoSimulation


class EpisodeCountsTest(unittest.TestCase):
    def test_counts_match_sumo_at_time_limit(self):
        project = Path(__file__).resolve().parents[1]
        spec = build_stl2_spec()

        def short_simulation(**kwargs):
            kwargs["episode_duration"] = 100
            return SumoSimulation(**kwargs)

        with TemporaryDirectory() as tmp, chdir(tmp):
            templates = Path("sumo_xml_template_files")
            shutil.copytree(project / templates, templates)
            network = CONFIG_4WAY_160M.name
            config_path = templates / network / f"{network}.sumocfg"
            config = ET.parse(config_path)
            output = ET.SubElement(config.getroot(), "output")
            summary_path = Path(tmp) / "summary.xml"
            ET.SubElement(output, "summary-output", value=str(summary_path))
            config.write(config_path, encoding="utf-8")

            with patch("experiment_common.SumoSimulation", short_simulation):
                result = _run_episode_worker((
                    230000, "baseline", spec.baseline.module, spec.baseline.cls,
                    spec.baseline.improvements, spec.baseline_module_defaults, None,
                    "High", 2050, "logs",
                ))
            last_step = ET.parse(summary_path).getroot().findall("step")[-1]

        generated = result["vehicles_generated"]
        departed = result["vehicles_departed"]
        arrived = result["vehicles_arrived"]
        self.assertEqual(generated, int(last_step.attrib["loaded"]))
        self.assertEqual(departed, int(last_step.attrib["inserted"]))
        self.assertEqual(arrived, int(last_step.attrib["arrived"]))
        self.assertGreater(generated, departed)
        self.assertGreater(departed, arrived)
        self.assertGreater(arrived, 0)
        self.assertEqual(result["end_time_s"], 100)
        self.assertEqual(result["stop_reason"], "time_limit")
