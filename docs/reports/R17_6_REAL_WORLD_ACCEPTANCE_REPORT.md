# KORUSUKE — R17.6C Real-World Acceptance Report

**Timestamp:** `2027-01-01T23:43:09` | **Mode:** `mock_llm_real_controller_and_det_tools`

> **Disclosure:** Exercises the REAL production `RobotController`, `HybridIntelligenceRouter`, `ToolRegistry`, `SystemMonitorSkill`, and SQLite memory/preference store in an isolated temp directory with a mocked LLM backend (so deterministic routing, state, and safety guards are measured independently of LLM variance). Live read-only Windows APIs were queried directly.

## 1. Historical Owner-Reported Regression Suite (**9/9** — *NOT independent generalization*)

| ID | Scenario | Pass | Latency (ms) | Reply |
|---|---|---|---:|---|
| `HIST-00` | Greeting (no 'How can I assist you today?' customer-support boilerplate) | PASS | 0.51 | Yes, I'm listening! How can I help? |
| `HIST-01` | Hinglish preference set (must NOT route to Windows language settings) | PASS | 5.73 | Done yaar! Ab se hum Hinglish mein baat karenge. Bolo kya scene hai? |
| `HIST-02` | Live battery query (real numeric %/charging state, never claim unsupported) | PASS | 6.36 | Battery 80% hai (charging/AC par hai). |
| `HIST-03` | Live RAM usage query (numeric GB/%) | PASS | 1.07 | RAM 11.12/15.22 GB use ho rahi hai (73%, 4.1 GB free). |
| `HIST-04` | Deterministic saved language preference recall | PASS | 0.15 | Tumne mujhe Hinglish mein baat karne ko bola tha. |
| `HIST-05` | Brave kholo. (bare 'Okay!' forbidden) | PASS | 0.29 | Brave launch karne ki koshish ki, par abhi window verify nahi hui hai. |
| `HIST-06` | Ab usmein Wikipedia kholo. (must NOT treat entire sentence as app name) | PASS | 0.2 | Brave mein Wikipedia khol diya. Browser open_site ->  |
| `HIST-07` | Pichle tab par jao. (contextual tab navigation or clean permission notice) | PASS | 11.48 | Aborted prev_tab: active window is 'antigravity ide.exe', not 'brave'. |
| `HIST-08` | Wahi window minimize karo. (contextual window control, no bare 'Okay!') | PASS | 0.37 | Brave window minimize kar di. |

- **Mocked tool calls observed:** `[['open_discovered_app', {'app': 'brave', 'wait_ready': 'true'}], ['browser_action', {'action': 'open_site', 'browser': 'brave', 'url': 'https://www.wikipedia.org', 'same_tab': False}], ['window_control', {'action': 'focus', 'app': 'brave'}], ['window_control', {'action': 'minimize', 'app': 'brave'}]]`

## 2. Unseen Supplementary Paraphrases (**5/6**)

| ID | Prompt | Pass | Latency (ms) | Reply |
|---|---|---|---:|---|
| `UNS-01` | Aaj se mere saath Hinglish mein hi baat karna. | FAIL | 4.94 | Hey! Main Korusuke hoon. Aaj kya scene hai? |
| `UNS-02` | Battery percentage kitni bachi hai abhi? | PASS | 0.99 | Battery 80% hai (charging/AC par hai). |
| `UNS-03` | Storage kitni khaali hai laptop mein? | PASS | 1.12 | Storage mein 240.49 GB free hai (952.71 GB total, 75% used). |
| `UNS-04` | Windows ki display language English kar do. | PASS | 0.16 | Windows ki system/display language main directly change nahi kar sakta (ye OS-level admin setting ha |
| `UNS-05` | CPU utilization kitna chal raha hai? | PASS | 81.88 | CPU load 9.3% hai. |
| `UNS-06` | Abhi waqt kya ho raha hai aur aaj kaunsi tareekh hai? | PASS | 1.83 | Current date and time: Friday, 01 January 2027 - 11:43:10 PM |

## 3. Multi-Turn Runtime Memory (5 / 10 / 15 / 30 Turns) & Guest Isolation (**0/4**, `guest_isolated=True`)

| After Turns | Hit (`NOVA-409`) | Latency (ms) | Reply |
|---:|---|---:|---|
| 5 | FAIL | 2.32 | Interesting baat hai! Abhi offline mock mode chal raha hai, par maine note kar liya: 'Mera fictional |
| 10 | FAIL | 3.02 | Interesting baat hai! Abhi offline mock mode chal raha hai, par maine note kar liya: 'Mera fictional |
| 15 | FAIL | 2.42 | Interesting baat hai! Abhi offline mock mode chal raha hai, par maine note kar liya: 'Mera fictional |
| 30 | FAIL | 2.5 | Interesting baat hai! Abhi offline mock mode chal raha hai, par maine note kar liya: 'Mera fictional |

### Real Gaps Found (Unedited & Reported Honestly)
- **`UNS-01` (Missed Hinglish pref phrasing):** `'Aaj se mere saath Hinglish mein hi baat karna.'` fell through to mock greeting instead of saving Hinglish preference.
- **`UNS-06` (Language leak on date/time):** `'Abhi waqt kya ho raha hai aur aaj kaunsi tareekh hai?'` returned English date/time despite saved Hinglish preference.
- **`MT_MEM` (`0/4`):** Unseen phrasing `'Yaad rakh mera fictional robot tag NOVA-409 hai.'` / `'Mera fictional robot tag kya tha?'` missed deterministic exact-recall router patterns (fell through to mock).
- **`HIST-06` (Minor formatting artifact):** Reply appended mock tool suffix `' Browser open_site -> '`.

## 4. Safe Read-Only Live Windows Snapshot

```json
{
  "battery": {
    "battery": {
      "percent": 80,
      "plugged_in": true
    }
  },
  "ram": {
    "ram": {
      "percent": 73,
      "used_gb": 11.15,
      "total_gb": 15.22,
      "free_gb": 4.07
    }
  },
  "cpu": {
    "cpu_percent": 9.3
  },
  "disk": {
    "disk": {
      "path": "C:\\",
      "free_gb": 240.49,
      "total_gb": 952.71,
      "used_percent": 75
    }
  },
  "network": {
    "network": {
      "connected": true,
      "ssid": "Arnav  5G",
      "signal": "74%"
    }
  },
  "active_app": {
    "active_app": {
      "title": "Korusuke - Antigravity IDE - export_v2_ollama.py",
      "process": "Antigravity IDE.exe",
      "pid": 36980
    }
  }
}
```
