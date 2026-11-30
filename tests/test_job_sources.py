import logging
import os
import unittest
from unittest.mock import MagicMock, patch

import pandas

from talent_agent.job_sources import (
    _JOBSPY_429_STATE,
    _JobSpyRateLimitFilter,
    _enrich_linkedin_descriptions,
    _fetch_linkedin_description,
    _jobspy_proxies,
    fetch_adzuna_jobs,
    fetch_jobspy_jobs,
    fetch_jobs,
    fetch_reed_jobs,
)
from talent_agent.researcher import normalize_jobs


def _response(payload):
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    return response


class JobSourceTests(unittest.TestCase):
    def test_unknown_source_is_rejected(self) -> None:
        with patch.dict(os.environ, {"JOB_SOURCE": "nope"}):
            with self.assertRaises(ValueError):
                fetch_jobs("x", "London", "past_week", 5)

    def test_dispatches_to_selected_source(self) -> None:
        with (
            patch.dict(os.environ, {"JOB_SOURCE": "reed"}),
            patch("talent_agent.job_sources.fetch_reed_jobs", return_value=[{"id": 1}]) as reed,
        ):
            self.assertEqual(fetch_jobs("x", "London", "past_week", 5), [{"id": 1}])
        reed.assert_called_once_with("x", "London", "past_week", 5)

    def test_multiple_sources_are_interleaved_and_receive_same_search(self) -> None:
        with (
            patch.dict(os.environ, {"JOB_SOURCE": " JobSpy, reed "}),
            patch("talent_agent.job_sources.fetch_jobspy_jobs", return_value=[{"id": "j1"}, {"id": "j2"}]) as jobspy,
            patch("talent_agent.job_sources.fetch_reed_jobs", return_value=[{"id": "r1"}]) as reed,
        ):
            result = fetch_jobs("x", "London", "past_24_hours", 5)

        self.assertEqual(result, [{"id": "j1"}, {"id": "r1"}, {"id": "j2"}])
        jobspy.assert_called_once_with("x", "London", "past_24_hours", 5)
        reed.assert_called_once_with("x", "London", "past_24_hours", 5)

    def test_invalid_or_duplicate_sources_are_rejected_before_fetching(self) -> None:
        for value in ("jobspy,nope", "jobspy,,reed", "jobspy,JOBSPY"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"JOB_SOURCE": value}),
                patch("talent_agent.job_sources.fetch_jobspy_jobs") as jobspy,
                patch("talent_agent.job_sources.fetch_reed_jobs") as reed,
            ):
                with self.assertRaises(ValueError):
                    fetch_jobs("x", "London", "past_week", 5)
                jobspy.assert_not_called()
                reed.assert_not_called()

    def test_source_error_is_logged_and_does_not_stop_other_sources(self) -> None:
        with (
            patch.dict(os.environ, {"JOB_SOURCE": "jobspy,reed"}),
            patch("talent_agent.job_sources.fetch_jobspy_jobs", return_value=[{"id": 1}]) as jobspy,
            patch(
                "talent_agent.job_sources.fetch_reed_jobs",
                side_effect=RuntimeError("Reed unavailable"),
            ) as reed,
            patch("sys.stderr"),
        ):
            result = fetch_jobs("x", "London", "past_week", 5)

        self.assertEqual(result, [{"id": 1}])
        jobspy.assert_called_once()
        reed.assert_called_once()

    def test_all_source_errors_return_an_empty_result_instead_of_crashing(self) -> None:
        with (
            patch.dict(os.environ, {"JOB_SOURCE": "jobspy,reed"}),
            patch(
                "talent_agent.job_sources.fetch_jobspy_jobs",
                side_effect=RuntimeError("LinkedIn unavailable"),
            ),
            patch(
                "talent_agent.job_sources.fetch_reed_jobs",
                side_effect=TimeoutError("Reed timed out"),
            ),
            patch("sys.stderr"),
        ):
            self.assertEqual(fetch_jobs("x", "London", "past_week", 5), [])

    def test_reed_results_normalize(self) -> None:
        payload = {"results": [{
            "jobId": 7, "jobTitle": "Platform Engineer", "employerName": "Acme",
            "locationName": "London", "jobUrl": "https://reed.co.uk/jobs/7",
            "jobDescription": "Contract role", "minimumSalary": 500, "maximumSalary": 600,
            "date": "01/01/2000",
        }]}
        with (
            patch.dict(os.environ, {"REED_API_KEY": "k"}),
            patch(
                "talent_agent.job_sources.requests.get",
                side_effect=[_response(payload), _response(payload), _response({"results": []}), _response(payload)],
            ),
        ):
            self.assertEqual(fetch_reed_jobs("pe", "London", "any_time", 1)[0]["id"], "reed-7")
            # The listing is dated 2000, so the one-week filter drops it.
            self.assertEqual(fetch_reed_jobs("pe", "London", "past_week", 1), [])
            jobs = normalize_jobs(fetch_reed_jobs("pe", "London", "any_time", 1))
        self.assertEqual(jobs[0]["company"], "Acme")

    def test_adzuna_results_normalize(self) -> None:
        payload = {"results": [{
            "id": "9", "title": "SRE", "company": {"display_name": "Beta"},
            "location": {"display_name": "Leeds"}, "redirect_url": "https://x/9",
            "description": "d", "salary_min": 50000, "salary_max": 60000, "contract_type": "permanent",
        }]}
        with (
            patch.dict(os.environ, {"ADZUNA_APP_ID": "a", "ADZUNA_APP_KEY": "b"}),
            patch("talent_agent.job_sources.requests.get", side_effect=[_response(payload), _response({"results": []})]),
        ):
            jobs = normalize_jobs(fetch_adzuna_jobs("sre", "Leeds", "past_week", 5))
        self.assertEqual((jobs[0]["company"], jobs[0]["employment_type"]), ("Beta", "permanent"))


class JobSpyRateLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        _JOBSPY_429_STATE["count"] = 0
        _JOBSPY_429_STATE["warned"] = False

    def test_429_filter_suppresses_repeated_errors_and_warns_once(self) -> None:
        rate_limit_filter = _JobSpyRateLimitFilter()
        record = logging.LogRecord(
            "jobspy.linkedin", logging.ERROR, __file__, 1,
            "response status code 429 (blocked: use a proxy)", None, None,
        )
        normal = logging.LogRecord(
            "jobspy.linkedin", logging.INFO, __file__, 1, "search page: 1", None, None,
        )
        with patch("sys.stderr") as stderr:
            self.assertFalse(rate_limit_filter.filter(record))
            self.assertFalse(rate_limit_filter.filter(record))
            self.assertTrue(rate_limit_filter.filter(normal))

        self.assertEqual(_JOBSPY_429_STATE["count"], 2)
        self.assertTrue(_JOBSPY_429_STATE["warned"])
        self.assertGreaterEqual(stderr.write.call_count, 1)

    def test_proxy_environment_is_parsed(self) -> None:
        with patch.dict(os.environ, {"JOBSPY_PROXIES": "http://a:1, http://b:2"}):
            self.assertEqual(_jobspy_proxies(), ["http://a:1", "http://b:2"])
        with patch.dict(os.environ, {"JOBSPY_PROXIES": ""}, clear=False):
            self.assertIsNone(_jobspy_proxies())

    def test_jobspy_passes_proxies_and_retries_a_blocked_linkedin_query(self) -> None:
        calls = {"count": 0}

        def fake_scrape(**kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                logging.getLogger("jobspy.linkedin").error(
                    "response status code 429 (blocked: use a proxy)"
                )
                return pandas.DataFrame()
            return pandas.DataFrame([{
                "site": "linkedin",
                "id": "1",
                "title": "Platform Engineer",
                "company": "Example Ltd",
                "location": "London",
                "job_url": "https://linkedin.com/jobs/view/1",
                "description": "Platform role",
            }])

        with (
            patch.dict(
                os.environ,
                {
                    "JOBSPY_SITES": "linkedin",
                    "JOBSPY_PROXIES": "http://proxy:8080",
                    "JOBSPY_RETRY_DELAY_SECONDS": "0",
                },
            ),
            patch("jobspy.scrape_jobs", side_effect=fake_scrape) as scrape,
            patch("sys.stderr"),
        ):
            jobs = fetch_jobspy_jobs("Platform Engineer contract", "London", "past_week", 5)

        self.assertEqual(calls["count"], 2)
        self.assertEqual(scrape.call_args.kwargs["proxies"], ["http://proxy:8080"])
        self.assertEqual(jobs[0]["title"], "Platform Engineer")


class LinkedInDescriptionTests(unittest.TestCase):
    def test_fetches_public_linkedin_description(self) -> None:
        response = MagicMock(
            status_code=200,
            text=(
                '<div class="show-more-less-html__markup">'
                "<p>Hello &amp; welcome to this platform engineering role with Kubernetes and AWS.</p>"
                "</div>"
            ),
        )
        with patch("talent_agent.job_sources.requests.get", return_value=response):
            description = _fetch_linkedin_description(
                "https://www.linkedin.com/jobs/view/4496336153"
            )

        self.assertEqual(
            description,
            "Hello & welcome to this platform engineering role with Kubernetes and AWS.",
        )

    def test_enriches_empty_linkedin_records(self) -> None:
        records = [
            {"url": "https://www.linkedin.com/jobs/view/1", "description": ""},
            {"url": "https://www.linkedin.com/jobs/view/2", "description": "Already present"},
        ]
        with (
            patch(
                "talent_agent.job_sources._fetch_linkedin_description",
                return_value="Recovered description",
            ) as fetch,
            patch.dict(
                os.environ,
                {"JOBSPY_ENRICH_LIMIT": "5", "JOBSPY_ENRICH_DELAY_SECONDS": "0"},
            ),
        ):
            _enrich_linkedin_descriptions(records, None)

        self.assertEqual(records[0]["description"], "Recovered description")
        self.assertEqual(records[1]["description"], "Already present")
        fetch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
