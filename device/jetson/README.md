# Jetson Nano camera and depth warnings

The Jetson D455 runs a local near-path warning from calibrated depth, independently of the laptop/cloud question-answer flow. Configurable defaults warn when the center-forward region stays within 0.9 m for three depth frames, say “Obstacle ahead. Please stop.” and play a short double beep through the USB headphones. The alert clears after the region is beyond 1.2 m. The D455's depth scale is read from the sensor at runtime. This prototype is not a certified mobility aid.

The camera sender captures JPEG color frames from the configured camera every six seconds and posts them to the laptop for cloud scene questions. It also polls for synthesized answers and plays them through the headphones. The independent depth service reads the D455 Z16 depth stream on-device. Camera, audio, depth, and network settings live in `.env` and are installed into each service at deployment.

## Install on the Nano

Copy `.env.example` to `.env`, then set the Nano address or addresses and review the device settings. From the Mac, start the full demo with:

```sh
bash start_sceneawareness_demo.sh
```

The launcher tries `JETSON_HOST_PRIMARY` first and `JETSON_HOST_FALLBACK` second, then detects the Mac's current LAN address and updates the Nano's server URL. The two sample addresses in `.env.example` are the previously configured addresses; change them when the Nano's address changes. The services start on Jetson boot and wait for network-online, but the laptop server must also be running and reachable on the same network. The Jetson uses `pyrealsense2` to obtain metric depth; the startup script installs the configured compatible wheel if it is missing. Headphone playback is serialized so a cloud answer and an obstacle alert do not overlap.

## Start and stop

Both Jetson services start on boot. To start them manually on the Nano:

```sh
sudo systemctl start sceneawareness-camera sceneawareness-depth-monitor
```

Stop it with:

```sh
sudo systemctl stop sceneawareness-camera sceneawareness-depth-monitor
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) on the laptop. The latest Nano frame appears automatically; type or dictate a question and the answer is shown in the browser and spoken through the Jetson headphones. Answer WAV files stay in the git-ignored server outbox until the Nano confirms playback, then are removed. The checked “Speak answers through Jetson headphones” option can be unchecked for a text-only reply.

The website can also sound an experimental center-path warning from its relative-depth estimate. Click **Enable site obstacle alerts** once; the browser will speak a warning and play a double buzzer through the laptop's current audio output. This site cue is separate from the Jetson D455 monitor and does not replace its calibrated depth alerts.

To inspect the services, run `sudo journalctl -u sceneawareness-camera -f` and `sudo journalctl -u sceneawareness-depth-monitor -f` on the Nano.

From the Mac, [`start_sceneawareness_demo.sh`](../../start_sceneawareness_demo.sh) starts the laptop server, updates/restarts both Jetson services, and opens Chrome.
