# Oracle Cloud Always Free (`ap-mumbai-1`) + WireGuard Split-Tunnel Setup

Keeps **TradeJack** running 100% locally on your Windows laptop while routing **only** Angel One SmartAPI traffic out through a **permanent, free Reserved Public IPv4 in Mumbai (`$0.00/mo`)**.

---

## Step 1 — Create Free Oracle Cloud VM + Reserved Public IPv4

1. Sign up at Oracle Cloud (`cloud.oracle.com`) and select **Home Region: `India West (Mumbai)` (`ap-mumbai-1`)**.
   *(Home region cannot be changed later — always pick Mumbai for lowest latency to BSE/Angel One.)*
2. Create an **Always Free** Compute Instance:
   - **Image:** Ubuntu `24.04` or `22.04`
   - **Shape:** `VM.Standard.E2.1.Micro` (Always Free) or `VM.Standard.A1.Flex` (Always Free ARM)
   - **SSH Keys:** Download and save the private key locally (`~/.ssh/tradejack-oci.key`).
3. **Assign a permanent Reserved Public IPv4:**
   - Open the instance → **Attached VNICs** → click the VNIC → **IPv4 Addresses** → `⋮` → **Edit**.
   - Select **Reserved public IP** → **Create new reserved public IP** (e.g. `tradejack-static-ip`).
   - Save and write down that permanent IPv4 (e.g. `140.238.x.x`). This IP **never changes**.
4. **Open UDP `51820` in Oracle VCN Security List:**
   - Click the VCN → Subnet → Default Security List → **Add Ingress Rules**:
     - Source CIDR: `0.0.0.0/0`
     - IP Protocol: `UDP`
     - Destination Port Range: `51820`

---

## Step 2 — Bootstrap WireGuard on the VM (Recommended: Local Client Keygen)

Generate your **client keypair locally on Windows** first so the client private key never leaves your laptop:

1. In **WireGuard for Windows**, click **Add Tunnel → Add empty tunnel...** and copy the shown **Public key** (`<CLIENT_PUBLIC_KEY>`).
2. Copy and run [server-setup.sh](server-setup.sh) on the VM with that public key:

```powershell
# From your Windows PC (PowerShell):
scp -i "$HOME\.ssh\tradejack-oci.key" D:\AlgoTrader\infra\oracle-wireguard\server-setup.sh ubuntu@<ORACLE_RESERVED_IP>:~/
ssh -i "$HOME\.ssh\tradejack-oci.key" ubuntu@<ORACLE_RESERVED_IP> "sudo bash ~/server-setup.sh 51820 <CLIENT_PUBLIC_KEY>"
```

Download the generated client config template (contains `<GENERATE_ON_WINDOWS_CLIENT>` — paste your local private key inside WireGuard for Windows), then delete it from the VM:

```powershell
scp -i "$HOME\.ssh\tradejack-oci.key" ubuntu@<ORACLE_RESERVED_IP>:/root/tradejack-mumbai.conf "$HOME\Downloads\tradejack-mumbai.conf"
# (If root scp is disabled, copy via sudo: ssh ... "sudo cat /root/tradejack-mumbai.conf" > "$HOME\Downloads\tradejack-mumbai.conf")
ssh -i "$HOME\.ssh\tradejack-oci.key" ubuntu@<ORACLE_RESERVED_IP> "sudo rm -f /root/tradejack-mumbai.conf /etc/wireguard/client_private.key"
```

*(If you omit `<CLIENT_PUBLIC_KEY>`, the script falls back to VM-side keygen with a `[SEC-07]` warning — always delete `/etc/wireguard/client_private.key` too after importing.)*

---

## Step 3 — Activate Split-Tunnel on Windows

1. Install **WireGuard for Windows** (`wireguard.com/install/`).
2. Click **Add Tunnel → Import tunnel(s) from file** and select `tradejack-mumbai.conf`.
3. Click **Activate**.
4. Verify split-tunneling in PowerShell:
   ```powershell
   # Confirm Angel One API host routes via WireGuard (10.88.0.1):
   Find-NetRoute -RemoteIPAddress 103.82.178.77
   # Normal browsing still exits straight from your home Wi-Fi IP:
   (Invoke-WebRequest -UseBasicParsing https://api.ipify.org).Content.Trim()
   ```

> **Important Note on `preflight.ps1` / `ANGEL_STATIC_IPV4`:**
> WireGuard `AllowedIPs` accepts **CIDR IP blocks only** (never hostnames like `api.ipify.org`). Because split-tunneling routes only the listed Angel One SmartAPI CIDRs through the tunnel, `https://api.ipify.org` still exits over your home ISP IP — causing `SmartAPIBroker._ensure_static_ip()` to fail closed in live mode. To pass live static-IP verification reliably, either host a lightweight IP-echo endpoint inside `10.88.0.1` (already routed through WireGuard) or switch `AllowedIPs` to full-tunnel (`0.0.0.0/0, ::/0`) with `ip6tables` rules so IPv6 cannot leak outside the tunnel. Do **not** rely on adding CDN IP-echo IPs alone, because if Angel One rotates IPs, orders could leak while the echo check still passes.

---

## Step 4 — Lock In the Permanent Static IP on Angel One (Do Once!)

1. Wait 7 days if you recently updated Primary Static IP — Angel One allows **1 update per week**.
2. On `https://smartapi.angelone.in/new/apps`, edit **`TradeJack`** → change **Primary Static IP** to **`<ORACLE_RESERVED_IP>`**.
3. Update `D:\AlgoTrader\.env`:
   ```env
   ANGEL_STATIC_IPV4=<ORACLE_RESERVED_IP>
   ANGEL_USE_IPV6_ENDPOINT=false
   ```
4. Re-check Angel One IP DNS targets occasionally:
   ```powershell
   Resolve-DnsName apiconnect.angelone.in -Type A
   Resolve-DnsName smartapisocket.angelone.in -Type A
   ```
   *(If Angel One ever changes those IPs, update `AllowedIPs` in your WireGuard client config.)*
