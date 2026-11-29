# Thana Bullions video maker

Makes the reels and TikTok videos for [thanabullions.com](https://thanabullions.com).

Every 10 minutes GitHub runs `render.py`, which asks the store whether a video is waiting. Each video
comes with a recipe, and the script renders it, adds the music if one is set, and sends the MP4 back
to the store, where the autopilot posts it.

- **Spotlight** (`motion.py`), for product and sale posts: the product is cut out of its photo,
  cleaned up so it looks sharp, and animated in a lit scene in its metal's colours: a turn into place
  with a reflection and a light sweep, a slow close-up over the metal, the name sliding into place
  (with the sale badge on sales) and an end card with the logo.
- **Scenes**, for everything else: smooth slow zooms over finished pictures, with crossfades.

Uses Pillow, numpy and ffmpeg.

Setup (once):

1. In WordPress, open **Social posts > Connections > Video maker** and click **Create the video maker key**.
2. Here on GitHub, open **Settings > Secrets and variables > Actions > New repository secret**,
   name it `THANA_KEY` and paste the key.
3. Back in WordPress, click **Make a test video**. It appears there within about 10 minutes.

Nothing secret is stored in this repository. Running it is free on GitHub for public repositories.
