# -*- coding: utf-8 -*-
"""تشغيل Heritage Color Studio وفتحه عبر نفق ngrok مع مصادقة."""

import os
import time
from pyngrok import conf, ngrok


def get_secret(name):
    value=os.getenv(name)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def main():
    token=get_secret("NGROK_AUTHTOKEN")
    username=get_secret("WEB_USERNAME")
    password=get_secret("WEB_PASSWORD")

    if not token:
        raise RuntimeError("أضف NGROK_AUTHTOKEN إلى متغيرات البيئة أو Kaggle Secrets.")
    if not username or not password:
        raise RuntimeError(
            "لأمان الرابط العام، أضف WEB_USERNAME وWEB_PASSWORD إلى Kaggle Secrets."
        )

    conf.get_default().auth_token=token

    from web_app import demo, THEME, CSS

    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        prevent_thread_lock=True,
        auth=(username,password),
        theme=THEME,
        css=CSS,
    )

    tunnel=ngrok.connect(addr=7860,proto="http")
    print("\n"+"="*68)
    print("HERITAGE COLOR STUDIO IS ONLINE")
    print("Public URL:",tunnel.public_url)
    print("Login username:",username)
    print("Password is not printed.")
    print("Press Ctrl+C to stop.")
    print("="*68+"\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Closing ngrok tunnel...")
    finally:
        ngrok.disconnect(tunnel.public_url)
        ngrok.kill()
        demo.close()


if __name__=="__main__":
    main()
