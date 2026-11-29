# Thana Bullions video maker

Makes the reels and TikTok videos for [thanabullions.com](https://thanabullions.com).

Every 10 minutes GitHub runs `render.py`, which asks the store whether a video is waiting. Each video
comes with a recipe: the pictures in order, how long each one shows and how the camera moves over it.
The script renders the video with smooth slow zooms and crossfades (Pillow and ffmpeg), adds the
music if one is set, and sends the MP4 back to the store, where the autopilot posts it.

Setup (once):

1. In WordPress, open **Social posts > Connections > Video maker** and click **Create the video maker key**.
2. Here on GitHub, open **Settings > Secrets and variables > Actions > New repository secret**,
   name it `THANA_KEY` and paste the key.
3. Back in WordPress, click **Make a test video**. It appears there within about 10 minutes.

Nothing secret is stored in this repository. Running it is free on GitHub for public repositories.
