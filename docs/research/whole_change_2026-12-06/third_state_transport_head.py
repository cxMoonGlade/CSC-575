"""Log HEAD-only probes of three routes to the same published Zenodo object."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

ROUTES = {
    "frozen_download_query": "https://zenodo.org/records/7544110/files/IDMT-SMT-GUITAR_V2.zip?download=1",
    "record_file_without_query": "https://zenodo.org/records/7544110/files/IDMT-SMT-GUITAR_V2.zip",
    "api_file_content": "https://zenodo.org/api/records/7544110/files/IDMT-SMT-GUITAR_V2.zip/content",
}


def probe(name, url):
    started = time.perf_counter()
    redirects = []

    class HeadsOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if urllib.parse.urlparse(newurl).hostname != "zenodo.org":
                raise ValueError(f"Redirect leaves official Zenodo host: {newurl}")
            redirects.append({"from": req.full_url, "to": newurl, "status": code})
            return urllib.request.Request(newurl, headers=dict(req.headers), method="HEAD")

    result = {"route": name, "url": url, "method": "HEAD", "application_body_bytes_read": 0,
              "started_utc": datetime.now(timezone.utc).isoformat(), "redirects": redirects}
    opener = urllib.request.build_opener(HeadsOnly())
    request = urllib.request.Request(url, headers={"User-Agent": "CSC475-source-transport-diagnostic", "Accept-Encoding": "identity"}, method="HEAD")
    try:
        with opener.open(request, timeout=35) as response:
            result.update(status=response.status, final_url=response.geturl(), headers=dict(response.headers))
    except urllib.error.HTTPError as error:
        result.update(status=error.code, final_url=error.geturl(), headers=dict(error.headers), error=str(error))
        error.close()
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result.update(wall_seconds=time.perf_counter() - started, requests=1 + len(redirects), retries=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(probe, name, url) for name, url in ROUTES.items()]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with (args.output / "head_events.jsonl").open("a") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
            print(json.dumps(result), flush=True)
    document = {"scope": "HEAD metadata only. No response bodies, audio samples or model outputs were read. Headers do not prove range-body availability or archive identity.",
                "requests": sum(r["requests"] for r in results), "retries": 0, "application_body_bytes_read": 0,
                "parallel_command_wall_before_final_write_seconds": time.perf_counter() - started, "routes": results}
    with (args.output / "run.json").open("x") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
