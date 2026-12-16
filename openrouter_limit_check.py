import requests
import json
import os

def check_request_limit():
    api_key = os.environ["OPENROUTER_API_KEY"]
    response = requests.get(
        url="https://openrouter.ai/api/v1/key",
        headers={
            "Authorization": f"Bearer {api_key}"
        }
    )

    print(response.json())

if __name__ == "__main__":
    check_request_limit()