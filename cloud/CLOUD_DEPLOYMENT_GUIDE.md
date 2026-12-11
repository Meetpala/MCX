# APEX-3 MCX Cloud Deployment & Broker Connection Guide

## 1. How the cloud server talks to the brokers

```
                 YOU (phone / laptop browser)
                           |
                 HTTPS  (reverse proxy, e.g. Caddy/nginx)
                           |
+--------------------------v------------------------------------------+
|  CLOUD VM  - Mumbai/Hyderabad region - ONE static public IPv4       |
|                                                                     |
|  Docker container: apex-mcx-engine  (TZ=Asia/Kolkata)               |
|                                                                     |
|   Dashboard (Flask, port 5000 -> published on 127.0.0.1:5002)       |
|        |                                                            |
|   StrategyEngine loop (every 3 s idle, 0.5 s with an order working) |
|        |                         |                                  |
|   DATA  (outbound HTTPS)    ORDERS (outbound HTTPS)                 |
|   Angel One SmartAPI        Zerodha Kite Connect                    |
|   - login: API key + PIN    - login: once a day in the browser      |
|     + TOTP, automatic       - LIMIT entries/exits, SL (stop-limit)  |
|   - quotes + 5m candles       protective orders, product MIS        |
|                             - order source IP must be whitelisted   |
+---------------------------------------------------------------------+
```

* All broker traffic is **outbound** from the VM. Nothing has to be opened to the internet except
  the HTTPS proxy in front of the dashboard.
* Angel One is used **only for prices**. Zerodha is used **only for orders, positions and margin**.
  The two brokers name the same contract differently (`SILVERMIC26FEBFUT` on Zerodha,
  `SILVERMIC27FEB26FUT` on Angel). At start-up the engine pairs them by expiry date and refuses to
  trade a symbol if the two expiries differ.
* No MARKET or SL-M orders are ever sent, by design, so a fill can never be far from the intended
  price. Entries are marketable LIMIT orders capped at 0.15% slippage.

## 2. Things only you can do (once)

| # | What | Where |
|---|------|-------|
| 1 | Reserve a **static IPv4** for the VM | Cloud console |
| 2 | Whitelist that IP for your Kite Connect app | developers.kite.trade -> your app |
| 3 | Set the app's **Redirect URL** to `https://<your-dashboard-domain>/auth/callback` | same page |
| 4 | Enable the **commodity (MCX) segment** on the Zerodha account | console.zerodha.com |
| 5 | Enable TOTP on Angel One and copy the TOTP secret | Angel One SmartAPI portal |
| 6 | Choose a long random `DASHBOARD_API_TOKEN` | `.env` on the VM |

## 3. Hosting choice

* **Oracle Cloud Always-Free VM** (Mumbai or Hyderabad) with a reserved public IP: Rs 0 / month.
* Any small paid Mumbai VM (about Rs 400-500 / month) works too.
* Google Cloud's free `e2-micro` is only free in US regions, so it is not a free option for Mumbai.
* The VM clock must be NTP-synced (default on Ubuntu). Quotes older or newer than 15 s versus the
  server clock are rejected as stale, so a drifting clock silently stops all trading.

## 4. Turn it on

### Step 1 - server
```bash
sudo apt update && sudo apt install -y docker.io docker-compose-plugin git
sudo usermod -aG docker $USER      # log out and back in afterwards
timedatectl status                 # must say "System clock synchronized: yes"
```

### Step 2 - code and secrets
```bash
git clone <your-private-repo-url> apex-mcx && cd apex-mcx
cp .env.example .env && nano .env
```
Fill in `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET`, `KITE_API_KEY`,
`KITE_API_SECRET`, `DASHBOARD_API_TOKEN`. Leave `LIVE_TRADING_ENABLED=false` for now.

### Step 3 - files and network the compose file expects
```bash
touch info.log apex3_journal.db    # must exist as FILES, otherwise Docker creates directories
mkdir -p data
docker network create apex-net 2>/dev/null || true   # shared with the reverse proxy
```

### Step 4 - start in paper mode (real Angel prices, simulated fills)
```bash
APEX3_MODE=paper APEX3_SYMBOLS=SILVERMIC docker compose up -d --build
docker compose logs -f apex3-mcx
curl -s http://127.0.0.1:5002/health
```

### Step 5 - open the dashboard
`https://<your-dashboard-domain>/?token=<DASHBOARD_API_TOKEN>`

Without `?token=` the page loads as an empty shell with no data and no controls. The token is no
longer handed to anonymous visitors, so keep the link private.

### Step 6 - going live (only after the checklist in section 7)
In `.env` set all three: `LIVE_TRADING_ENABLED=true`, `STATIC_IP_CONFIGURED=true`,
`SEBI_COMPLIANCE_ACKNOWLEDGED=true`, then:
```bash
APEX3_MODE=live APEX3_SYMBOLS=SILVERMIC docker compose up -d
```
The engine refuses new entries in live mode if any of the three flags is missing.

## 5. Daily routine

1. **Kite login, once a day.** Zerodha access tokens expire every morning (around 06:00 IST) and
   Zerodha does not allow this step to be automated. Open the dashboard and press *Login with
   Kite* (or visit `/login/kite`). After you log in, Zerodha redirects to `/auth/callback`; the
   engine stores the token, un-pauses itself and immediately runs the late-start reconcile. No
   restart is needed.
2. **Restart the container once a day before 09:00** (for example a cron job at 08:30:
   `docker compose restart apex3-mcx`). The active futures contract is chosen at start-up; a
   process left running for weeks will not roll to the next contract by itself.
3. Angel One logs itself in with TOTP; nothing to do.

## 6. Starting late (09:50, 11:30, 19:40 ...)

Starting late is supported. When the engine starts, or when you finish the Kite login:

1. Today's 5-minute candles are fetched from Angel from the session open, and the opening range
   (Morning 09:00-09:15; COMEX 17:00-17:30 in US summer time, 18:00-18:30 in US winter time) is
   rebuilt from them.
2. Open positions and orders at Zerodha are reconciled; a position found without a stop gets one.
3. The most recent completed 5-minute bar is evaluated. A setup is taken only if the live price is
   still within 0.15% of that bar's close - a breakout that has already run is skipped, not chased.

What a late start cannot do: it does not take trades whose signal bar has already passed, and it
only enters inside the entry windows - Morning 09:15-13:30, COMEX 18:45-21:45 (summer) or
19:30-22:15 (winter). Switch it on at 14:00 and it will wait for the evening session.

## 7. Before real money

* Run at least 2-3 weeks in paper mode on the VM and compare every paper trade with the chart.
* Capital: one SILVERMIC lot is about Rs 1.7 lakh of exposure. With the configured limits the
  sizer does not allow a single lot below roughly Rs 1 lakh of account capital. At Rs 30,000 the
  engine will run, show signals and place **zero** orders (`INSUFFICIENT_CAPITAL_FOR_ONE_LOT`).
* First live session: watch one complete trade (entry -> stop order visible in Kite -> exit) and
  keep Kite open on your phone so you can square off by hand.
* MCX holidays and evening-only sessions are not the same as NSE holidays; check the MCX
  calendar and update `apex3/config.yaml` (the list currently ends in 2026).
