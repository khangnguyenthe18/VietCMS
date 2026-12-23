
```bash
docker-compose up -d
```

## 🌐 Expose ra internet (tùy chọn)

**Ngrok (cho Admin UI):**
```bash
    cp ngrok.example.yml ngrok.yml   # rồi điền authtoken của bạn vào ngrok.yml
    ngrok http 80 --config ngrok.yml
``` 

**Cloudflared (cho Demo Website):**
```bash
cloudflared tunnel --url http://localhost:5000
```
