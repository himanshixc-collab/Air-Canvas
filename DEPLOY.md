# Put Air Canvas online (Streamlit Community Cloud)

1. Upload every file in this folder to the top level of a GitHub repository.
2. On share.streamlit.io choose Create app and pick the repository.
3. Main file path: `streamlit_app.py`  (not app.py)
4. Advanced settings > Python version: 3.12
5. If the video never connects, add a TURN server. Create a Cloudflare Realtime
   TURN key, then paste this into the app's Secrets:

       CLOUDFLARE_TURN_KEY_ID = "your key id"
       CLOUDFLARE_TURN_KEY_API_TOKEN = "your api token"

   Never put these values in GitHub.

If you already deployed the app, delete it and deploy again so the Python
version and main file take effect.
