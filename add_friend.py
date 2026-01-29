#!/usr/bin/env python3
import json, os, re, subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset"
CONFIG = BASE / "config.json"

def die(msg: str, code=1):
    print(f"[ERROR] {msg}")
    sys.exit(code)

def run(cmd, check=True):
    print(f"[CMD] {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)

def slugify_name(raw: str) -> str:
    raw = raw.strip().lower()
    raw = re.sub(r"\s+", "_", raw)
    raw = re.sub(r"[^a-z0-9_]+", "", raw)
    return raw

def ensure_tools():
    # rpicam-jpeg is required
    r = subprocess.run(["bash", "-lc", "command -v rpicam-jpeg >/dev/null && echo OK || echo NO"], capture_output=True, text=True)
    if "OK" not in r.stdout:
        die("rpicam-jpeg not found. Install rpicam-apps: sudo -E apt-get install -y rpicam-apps")

def load_cfg():
    if not CONFIG.exists():
        die(f"config.json not found at: {CONFIG}")
    try:
        return json.loads(CONFIG.read_text())
    except Exception as e:
        die(f"Failed to read config.json: {e}")

def save_cfg(cfg):
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup = CONFIG.with_suffix(f".json.bak_{ts}")
    backup.write_text(CONFIG.read_text())
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(f"[OK] Updated config.json (backup: {backup.name})")

def ensure_user_entry(cfg, name: str):
    cfg.setdefault("authorized", [])
    # Find existing
    for ent in cfg["authorized"]:
        if ent.get("name") == name:
            ent.setdefault("rfid_uids", [])
            return ent
    # Create new
    ent = {"name": name, "rfid_uids": []}
    cfg["authorized"].append(ent)
    return ent

def capture_photos(name: str, count: int, preview: int = 1, delay: float = 0.5):
    user_dir = DATASET / name
    user_dir.mkdir(parents=True, exist_ok=True)

    print("")
    print("=== Photo capture tips ===")
    print("- Look at the camera, move your head slightly each shot")
    print("- Try: normal face, slight left, slight right, closer, further")
    print("- Make sure lighting is decent")
    print("Press Ctrl+C to abort.\n")

    ts = time.strftime("%Y%m%d_%H%M%S")
    for i in range(1, count + 1):
        out = user_dir / f"{name}_{ts}_{i:03d}.jpg"
        # Using rpicam-jpeg (reliable on Debian trixie)
        # --timeout 1 : short capture
        # --nopreview can be removed if you want preview window from rpicam (but preview sometimes steals focus)
        cmd = [
            "rpicam-jpeg",
            "--timeout", "700",
            "--width", "1280",
            "--height", "720",
            "--quality", "92",
            "--output", str(out),
        ]
        # Optionally disable preview (default is preview ON in some setups)
        if not preview:
            cmd.insert(1, "--nopreview")

        run(cmd)
        print(f"[OK] Saved {out.relative_to(BASE)}")
        time.sleep(delay)

    print(f"\n[OK] Captured {count} photos into {user_dir.relative_to(BASE)}")

def train_encodings():
    # model_training.py should generate encodings.pickle
    mt = BASE / "model_training.py"
    if not mt.exists():
        die("model_training.py not found in project root.")
    print("\n[INFO] Training encodings (this may take a bit)...")
    run([sys.executable, str(mt)])
    enc = BASE / "encodings.pickle"
    if not enc.exists():
        die("Training finished but encodings.pickle not found. Check model_training.py output.")
    print("[OK] encodings.pickle updated")

def read_rfid_uid():
    # UID-only read (most reliable)
    try:
        from SimpleMFRC522 import SimpleMFRC522
    except Exception as e:
        die(f"Could not import SimpleMFRC522: {e}")

    reader = SimpleMFRC522()
    print("\nTap RFID card now (waiting up to ~30 seconds). Ctrl+C to skip.")
    t0 = time.time()
    while True:
        if time.time() - t0 > 30:
            return None
        try:
            if hasattr(reader, "read_id_no_block"):
                uid = reader.read_id_no_block()
                if uid:
                    return str(uid)
            elif hasattr(reader, "read_id"):
                # read_id blocks, so only call it once if no-block isn't available
                return str(reader.read_id())
            else:
                rid, _txt = reader.read()
                return str(rid)
        except KeyboardInterrupt:
            return None
        except Exception:
            time.sleep(0.2)

def main():
    ensure_tools()
    DATASET.mkdir(parents=True, exist_ok=True)

    raw = input("Friend name (example: Jaryd): ").strip()
    if not raw:
        die("Name cannot be empty.")
    name = slugify_name(raw)
    if not name:
        die("Name became empty after cleanup. Use letters/numbers (example: jaryd).")

    cfg = load_cfg()

    # How many photos
    default_n = 25
    try:
        n = input(f"How many photos to capture? [default {default_n}]: ").strip()
        count = int(n) if n else default_n
    except Exception:
        die("Invalid number.")
    if count < 10:
        print("[WARN] 10+ photos recommended. Continuing anyway.")

    # Preview choice
    pv = input("Use rpicam preview window? (y/n) [default y]: ").strip().lower()
    preview = 0 if pv == "n" else 1

    print(f"\n[INFO] Creating dataset folder: dataset/{name}")
    capture_photos(name=name, count=count, preview=preview, delay=0.35)

    train_encodings()

    # RFID bind
    ent = ensure_user_entry(cfg, name)
    print("\n[INFO] RFID binding (optional).")
    print("NOTE: Same RFID UID CAN be added for multiple users (allowed).")
    ans = input("Bind an RFID card to this person now? (y/n) [default y]: ").strip().lower()
    if ans == "n":
        save_cfg(cfg)
        print("\n✅ Done. You can now run: python facial_recognition_hardware.py")
        return

    uid = read_rfid_uid()
    if not uid:
        print("[WARN] No UID captured. Saving user without RFID.")
        save_cfg(cfg)
        print("\n✅ Done. You can bind RFID later by re-running add_friend.py and choosing the same name.")
        return

    if uid not in ent["rfid_uids"]:
        ent["rfid_uids"].append(uid)
        print(f"[OK] Added UID {uid} to user {name}")
    else:
        print(f"[OK] UID {uid} already exists for user {name}")

    save_cfg(cfg)
    print("\n✅ Done.")
    print("Next:")
    print("  1) Run hardware: python facial_recognition_hardware.py")
    print("  2) Trigger Door PIR and test face + RFID.")

if __name__ == "__main__":
    main()
