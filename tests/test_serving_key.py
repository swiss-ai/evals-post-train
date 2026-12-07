import subprocess
import unittest
from pathlib import Path

from scripts.common.endpoints import endpoint

REPO = Path(__file__).resolve().parents[1]


def serving_key(url: str) -> str:
    script = ('set -euo pipefail; source scripts/common/secrets.sh; '
              'CSCS_SERVING_API=serving; CSCS_SERVING_API_PERSONAL=personal; serving_key "$1"')
    return subprocess.run(["bash", "-c", script, "bash", url], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout


class ServingKeyTest(unittest.TestCase):
    def test_the_gateway_without_a_rate_limit_takes_the_personal_key(self):
        url = endpoint("swissai_gateway_unlimited")["base_url"]
        self.assertEqual(serving_key(url), "personal")
        self.assertEqual(serving_key(url + "/chat/completions"), "personal")

    def test_every_other_url_takes_the_serving_key(self):
        for url in (endpoint("swissai_gateway")["base_url"], "http://nid001234:8000/v1",
                    "https://api.inference.cscs.ch.example.org/v1", ""):
            self.assertEqual(serving_key(url), "serving", url)


def endpoint_key(url: str, setup: str = "") -> subprocess.CompletedProcess:
    script = ('set -euo pipefail; source scripts/common/secrets.sh; unset JUDGE_API_KEY; '
              'CSCS_SERVING_API=serving; CSCS_SERVING_API_PERSONAL=personal; ' + setup +
              ' export_endpoint_key JUDGE_API_KEY "$1"; bash -c \'printf %s "${JUDGE_API_KEY:-unset}"\'')
    return subprocess.run(["bash", "-c", script, "bash", url], cwd=REPO, capture_output=True, text=True)


class EndpointKeyTest(unittest.TestCase):
    UNLIMITED = endpoint("swissai_gateway_unlimited")["base_url"]

    def test_each_cscs_gateway_gets_its_key(self):
        self.assertEqual(endpoint_key(self.UNLIMITED).stdout, "personal")
        self.assertEqual(endpoint_key(endpoint("swissai_gateway")["base_url"]).stdout, "serving")

    def test_the_gateway_key_replaces_one_already_set(self):
        self.assertEqual(endpoint_key(self.UNLIMITED, "JUDGE_API_KEY=other;").stdout, "personal")

    def test_a_server_of_ones_own_gets_no_cscs_key(self):
        self.assertEqual(endpoint_key("http://nid001234:8000/v1").stdout, "local")
        self.assertEqual(endpoint_key("http://nid001234:8000/v1", "JUDGE_API_KEY=mine;").stdout, "mine")
        self.assertEqual(endpoint_key("").stdout, "unset")

    def test_a_missing_gateway_key_stops_the_run(self):
        result = endpoint_key(self.UNLIMITED, "CSCS_SERVING_API_PERSONAL=;")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CSCS_SERVING_API_PERSONAL", result.stderr)
