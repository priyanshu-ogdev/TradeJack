# TradeJack Network & Permanent Static IPv4 Architecture

Running **TradeJack** directly on your laptop **is supported**, as long as every live Angel One SmartAPI order originates from a **dedicated, exclusive Static IPv4** registered on `smartapi.angelone.in`.

---

## 1. Can We Use Cloudflare? (Verified Answer)

| Service | Dedicated Static Outbound IPv4? | Cost | Safe / Compliant for SmartAPI? |
|---|---|---|---|
| **Cloudflare WARP / Zero Trust (Free / Pay-as-you-go)** | **No** — shared dynamic pool IPs | $0 – $7/user/mo | **No** — shared IPs violate Angel One's 1-IP-per-client rule and rotate |
| **Cloudflare Zero Trust Dedicated Egress IPs** | **Yes** | **Enterprise only** (thousands $/mo) | Technically yes, economically impractical for retail |
| **Cloudflare Tunnel (`cloudflared`)** | **Inbound only** (not outbound!) | Free | Great later for a **read-only phone status dashboard**, does **not** fix order-egress IP |

**Conclusion:** Do **not** rely on Cloudflare WARP/Tunnel to satisfy SmartAPI's outbound Static IP requirement.

---

## 2. Recommended Permanent Laptop-First Options

### Option A — Oracle Cloud Always Free (Mumbai `ap-mumbai-1`) + Split-Tunnel Proxy (**₹0/month**)
Run **TradeJack** locally on your laptop, and route **only** Angel One API traffic through your own private, single-tenant Mumbai VM with a **Reserved Public IPv4** (`$0.00/mo` Always Free).

```text
[ Your Laptop (TradeJack + local .env + local ledger) ]
         |
         +-- Normal web/browsing ---> Direct Home Wi-Fi (fast, untouched)
         |
         +-- SmartAPI orders/auth --> Encrypted WireGuard / SSH-SOCKS5 tunnel
                                             |
                                    [ Your Oracle Mumbai VM ]
                                    (Reserved Static IPv4 — $0/mo)
                                             |
                                    [ Angel One SmartAPI (BFO) ]
```

**Ready-to-run setup bundle:** See [infra/oracle-wireguard/README.md](../infra/oracle-wireguard/README.md), [server-setup.sh](../infra/oracle-wireguard/server-setup.sh), and [tradejack-mumbai.conf.template](../infra/oracle-wireguard/tradejack-mumbai.conf.template).

**One-time setup outline:**
1. Create an **Oracle Cloud** account and choose home region **`ap-mumbai-1` (Mumbai)** *(closest to BSE/Angel One servers)*.
2. Provision 1 **Always Free** compute instance (`VM.Standard.E2.1.Micro` or ARM `A1.Flex`, Ubuntu 22.04/24.04).
3. In Networking → Reserved Public IPs, create a **Reserved Public IPv4** and attach it to the VM (Always Free: `$0.00`).
4. Install **WireGuard** (or configure a locked-down SSH-key-only tunnel) on the VM.
   - Keep `PersistentKeepalive = 25` on the laptop client.
   - Route only Angel One SmartAPI destination IPs/subnets (or run `TradeJack` behind a local proxy bound to the tunnel).
5. Whitelist that **single Reserved Static IPv4** in `smartapi.angelone.in/new/apps` (**Primary Static IP**) and set `ANGEL_STATIC_IPV4=<that_ip>` in `.env`.
6. Once set, you **never** change it again (no weekly ISP IP rotations).

### Option B — AWS Lightsail Mumbai (`ap-south-1`) + Split-Tunnel (**~₹400/mo**)
Same diagram as Option A, using the lowest AWS Lightsail Linux bundle in Mumbai.
- **Static IPv4 is free while attached** to a running instance (only unattached idle IPs incur `$0.005/hr`).
- Good fallback if Oracle Cloud signup has card/capacity delays.
- Cost is a **deductible business expense** once **TradeJack** is formalized.

### Option C — Home Broadband ISP Static IPv4 Add-on (**~₹100–₹300/mo**)
Ask your ISP (Airtel/ACT/JioFiber Business/Excitel) to assign a **dedicated static IPv4**.
- Zero VMs, zero tunnels — TradeJack connects straight from your laptop.
- Note: Unlike a Mumbai cloud VPS, laptop Wi-Fi/power drops are still on your side (exchange-side `STOPLOSS_LIMIT` orders still protect open positions!).

---

> **Dual-Stack IPv6 Endpoint (`SmartAPI v2`):**
> Angel One also serves `https://apiconnect-v2.angelone.in` (dual-stack IPv4/IPv6). If your ISP provides a sticky IPv6 address (with Windows randomized privacy suffixes disabled), set `ANGEL_STATIC_IPV6=<your_ipv6>` and `ANGEL_USE_IPV6_ENDPOINT=true` in `.env`, and register that IPv6 as your Primary Static IP on `smartapi.angelone.in/new/apps`. Note that `SmartWebSocketV2` (`smartapisocket.angelone.in`) is Cloudflare-fronted.

## 3. Compliance & Security Rules for Any Tunnel

1. **Exclusive ownership:** Never share your static IP or proxy with any other Angel One account or third-party algo tool.
2. **Fail-closed preflight:** `SmartAPIBroker._ensure_static_ip()` verifies the active egress IP (`ANGEL_STATIC_IPV4` or `ANGEL_STATIC_IPV6` when `ANGEL_USE_IPV6_ENDPOINT=true`) before connecting and periodically during live sessions. With IPv4 split-tunneling, `AllowedIPs` accepts **CIDRs only** (never hostnames); either use a full tunnel (`0.0.0.0/0, ::/0`) with IPv6 blocked/routed or run an internal IP-echo endpoint on the tunnel interface (`10.88.0.1`) so `_ensure_static_ip()` verifies the exact same egress path as SmartAPI.
3. **Always protect positions on the exchange:** `BFO` stops use `variety="STOPLOSS"`, `ordertype="STOPLOSS_LIMIT"` (never script-only stops), so a laptop Wi-Fi drop or power cut never leaves an open option leg naked.
4. **Never commit secrets:** Keep `.env`, SSH keys, and WireGuard private keys outside git.
