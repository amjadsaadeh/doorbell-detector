# Label Studio storage sync

`labelstudio-sync.sh` asks Label Studio to sync every cloud storage of a
project and waits for each to finish:

- **import storages** (bucket → Label Studio): `raw/` and
  `raw/esp32-recordings/<device>/` — new recordings become tasks.
- **export storages** (Label Studio → bucket): `annotations/` backup.

Imports run first. Any failed, errored or timed-out sync makes the script exit
non-zero, so the systemd unit is marked failed and the journal shows why.
Needs `curl` and `jq`.

## Manual run

```bash
ops/labelstudio-sync/labelstudio-sync.sh --env-file .env --dry-run   # list only
ops/labelstudio-sync/labelstudio-sync.sh --env-file .env             # sync
LS_SYNC_DIRECTION=import ops/labelstudio-sync/labelstudio-sync.sh --env-file .env
```

## Install the timer

```bash
sudo install -m 755 ops/labelstudio-sync/labelstudio-sync.sh /usr/local/bin/
sudo install -m 644 ops/labelstudio-sync/labelstudio-sync.{service,timer} /etc/systemd/system/
sudo install -m 600 ops/labelstudio-sync/labelstudio-sync.env.example /etc/labelstudio-sync.env
sudoedit /etc/labelstudio-sync.env                 # URL + token
sudo systemctl daemon-reload
sudo systemctl start labelstudio-sync.service      # one run now, to check
journalctl -u labelstudio-sync -n 50
sudo systemctl enable --now labelstudio-sync.timer
systemctl list-timers labelstudio-sync.timer
```

The schedule (hourly by default) is `OnCalendar=` in the `.timer`; override it
without editing the file via `sudo systemctl edit labelstudio-sync.timer`.
