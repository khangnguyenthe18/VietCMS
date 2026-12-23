# VietCMS Moderation SDK for Python

```python
from vietcms_moderation import ModerationClient, ModerationAPIError

client = ModerationClient(
    api_key="sk_live_...",
    hmac_secret="whsec_...",
    base_url="http://localhost/api/v1",
)

try:
    job = client.submit_job("Sản phẩm rất tốt", comment_id="42")
    print(client.get_job_status(job["job_id"]))
except ModerationAPIError as error:
    print(error.status_code, error.error)
```

Check incoming webhooks with `WebhookHandler(hmac_secret).verify_signature(body, header)`,
where `body` is the raw request body. A webhook can arrive more than once, so ignore a
`job_id` that you have already handled.
