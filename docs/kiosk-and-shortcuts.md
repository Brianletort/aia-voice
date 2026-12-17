# Mobile PWA, Wall Kiosks, Privacy Tiers & Shortcuts

The web interface served by `voice-bridge` (`/`) adapts across phones, tablets, desktop browsers, Home Assistant dashboards, and dedicated wall panels using URL parameters—requiring zero native app store builds.

## URL Query Parameters

| Parameter | Values | Effect |
|---|---|---|
| `mode` | `kiosk` \| `panel` | Enlarges live captions for across-the-room readability (`kiosk`) or enables two-column landscape layout (`panel`). |
| `room` | e.g. `kitchen`, `office`, `bedroom` | Passes room context to smart-home tools so *"Turn on the lights"* or *"Make it warmer"* targets the current room automatically. |
| `trust` (or `tier`) | `private` (default) \| `shared` | `shared` enables wake-word guarded mode by default, instructs context tools to redact `private`/`restricted` items, and hides the visual conversation `<drawer>`. |
| `attention` | `open` \| `guarded` | `guarded` ignores ambient speech unless addressed (*"AIA ..."* / *"Hey AIA ..."*) or spoken within the `8 s` follow-up window after AIA replies. |
| `autostart` | `1` | Shows a full-screen one-tap WebAudio unlock overlay ideal for wall tablets and iOS Shortcuts. |
| `voice` | `aia-blend` \| `aia-heart` \| ... | Selects the initial TTS voice profile. |

### Example Device URLs

- **Personal Phone PWA (Full Context + Drawer):**
  `https://voice.example.ts.net/`
- **Kitchen Wall Tablet (Shared Privacy + Room-Scoped + Guarded Wake Word):**
  `https://voice.example.ts.net/?mode=kiosk&room=kitchen&trust=shared&attention=guarded&autostart=1`
- **Office Desk Landscape Panel (Private + Landscape Layout):**
  `https://voice.example.ts.net/?mode=panel&room=office&trust=private&autostart=1`

---

## iPhone Action Button / Siri Hands-Free Launch

iOS restricts background WebAudio microphone capture to the active foreground app, but a 2-step **Apple Shortcut** gives instant one-press or *"Hey Siri, talk to AIA"* launch:

1. Open the **Shortcuts** app on iOS and tap **+** to create a new Shortcut named **`Talk to AIA`**.
2. Add action **Open URLs** and set the URL to:
   `https://<your-tailscale-or-https-host>/?autostart=1`
3. *(Optional)* Go to **Settings → Action Button → Shortcut** and select **`Talk to AIA`**, or invoke hands-free via *"Hey Siri, Talk to AIA"*.
4. Add the page to your Home Screen (**Share → Add to Home Screen**) for full-screen pure-black OLED standalone mode.

---

## Embedding in Home Assistant Dashboards

Add a **Webpage Card** (`iframe`) to any Home Assistant Lovelace dashboard (requires HTTPS if Home Assistant is served over HTTPS):

```yaml
type: iframe
url: https://voice.example.ts.net/?mode=panel&room=living_room&trust=shared&attention=guarded
aspect_ratio: 65%
title: AIA Voice
```

Ensure your browser/companion app grants microphone permission to the embedded origin.
