"""Run against the two running services. Optionally build/activate a supplied corpus."""
import argparse
import time

import httpx


def smoke(index_url, query_url, corpus, question):
    with httpx.Client(timeout=180) as client:
        if corpus:
            response = client.post(index_url + "/indexes/build", json={"path": corpus})
            response.raise_for_status()
            index_id = response.json()["index_id"]
            deadline = time.monotonic() + 7200
            while time.monotonic() < deadline:
                response = client.get(f"{index_url}/indexes/{index_id}")
                response.raise_for_status()
                status = response.json()
                if status["state"] == "failed":
                    raise RuntimeError(status["error"])
                if status["state"] == "ready":
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Index build timed out")
            client.post(f"{index_url}/indexes/{index_id}/activate").raise_for_status()
        ready = client.get(index_url + "/ready")
        ready.raise_for_status()
        response = client.post(query_url + "/query", json={"question": question})
        response.raise_for_status()
        result = response.json()
        assert result["index_id"] == ready.json()["index_id"]
        assert result["answer"].strip() and all(s["text"].strip() for s in result["sources"]) and result["sources"]
        print(result["answer"], [s["id"] for s in result["sources"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", help="JSON filename under the index service data_dir")
    parser.add_argument("--question", default="Какой город является столицей Исландии?")
    parser.add_argument("--index-url", default="http://127.0.0.1:8001")
    parser.add_argument("--query-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    smoke(args.index_url, args.query_url, args.corpus, args.question)
