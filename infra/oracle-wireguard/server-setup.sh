#!/usr/bin/env bash
# TradeJack — Oracle Cloud Always Free (ap-mumbai-1) WireGuard Split-Tunnel Bootstrap
# Run on a fresh Ubuntu 22.04/24.04 VM with a Reserved Public IPv4 attached.
# Usage: sudo bash server-setup.sh [WG_PORT] [CLIENT_PUBLIC_KEY]
set -euo pipefail

WG_PORT="${1:-51820}"
CLIENT_PUB_ARG="${2:-}"
if ! [[ "${WG_PORT}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: WG_PORT must be an integer in [1, 65535], got '${WG_PORT}'" >&2
  exit 1
fi
WG_PORT_NUM=$((10#${WG_PORT}))
if (( WG_PORT_NUM < 1 || WG_PORT_NUM > 65535 )); then
  echo "ERROR: WG_PORT must be an integer in [1, 65535], got '${WG_PORT}'" >&2
  exit 1
fi
WG_PORT="${WG_PORT_NUM}"
WG_IF="wg0"
SERVER_TUN_IP="10.88.0.1"
CLIENT_TUN_IP="10.88.0.2"
WG_DIR="/etc/wireguard"

# Current Angel One SmartAPI IPv4 endpoints (re-verify periodically with Resolve-DnsName / dig).
# Note: apiconnect-v2.angelone.in also serves IPv6 and smartapisocket uses Cloudflare anycast IPs.
ANGEL_CIDRS=("103.82.178.77/32" "172.64.149.79/32" "104.18.38.177/32")
ANGEL_ALLOWED_IPS="103.82.178.77/32, 172.64.149.79/32, 104.18.38.177/32, ${SERVER_TUN_IP}/32"

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: run as root (sudo bash server-setup.sh [WG_PORT] [CLIENT_PUBLIC_KEY])" >&2
  exit 1
fi

PRIMARY_NIC="$(ip -4 route show default | awk '{print $5; exit}')"
if ! [[ "${PRIMARY_NIC}" =~ ^[a-zA-Z0-9._-]+$ ]]; then
  echo "ERROR: invalid detected PRIMARY_NIC '${PRIMARY_NIC}'" >&2
  exit 1
fi
PUBLIC_IPV4="$(curl -4 -fsS --noproxy '*' --proto '=https' --tlsv1.2 --max-time 5 https://api.ipify.org || curl -4 -fsS --noproxy '*' --proto '=https' --tlsv1.2 --max-time 5 https://checkip.amazonaws.com)"
PUBLIC_IPV4="$(echo "${PUBLIC_IPV4}" | tr -d '[:space:]')"

if [[ -z "${PRIMARY_NIC}" || -z "${PUBLIC_IPV4}" ]]; then
  echo "ERROR: failed to detect primary NIC (${PRIMARY_NIC}) or public IPv4 (${PUBLIC_IPV4})" >&2
  exit 1
fi
if ! [[ "${PUBLIC_IPV4}" =~ ^((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$ ]]; then
  echo "ERROR: invalid detected PUBLIC_IPV4 '${PUBLIC_IPV4}'" >&2
  exit 1
fi

echo "==> Installing wireguard and iptables-persistent..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y wireguard iptables-persistent curl

echo "==> Hardening IPv4 forwarding (IPv6 forwarding disabled, rp_filter=1)..."
cat >/etc/sysctl.d/99-tradejack-wireguard.conf <<EOF
net.ipv4.ip_forward=1
net.ipv6.conf.all.forwarding=0
net.ipv4.conf.all.rp_filter=1
EOF
sysctl --system >/dev/null

echo "==> Generating WireGuard keys in ${WG_DIR} (mode 0600)..."
umask 077
mkdir -p "${WG_DIR}"
if [[ ! -f "${WG_DIR}/server_private.key" ]]; then
  wg genkey | tee "${WG_DIR}/server_private.key" | wg pubkey > "${WG_DIR}/server_public.key"
fi
if [[ -n "${CLIENT_PUB_ARG}" ]]; then
  if ! [[ "${CLIENT_PUB_ARG}" =~ ^[A-Za-z0-9+/]{43}=$ ]]; then
    echo "ERROR: CLIENT_PUBLIC_KEY must be a valid 44-char base64 WireGuard public key" >&2
    exit 1
  fi
  CLIENT_PUB="${CLIENT_PUB_ARG}"
  CLIENT_PRIV="<GENERATE_ON_WINDOWS_CLIENT>"
else
  echo "WARNING [SEC-07]: No CLIENT_PUBLIC_KEY supplied; generating client key on VM." >&2
  echo "WARNING [SEC-07]: After download, run: sudo rm -f ${WG_DIR}/client_private.key /root/tradejack-mumbai.conf" >&2
  if [[ ! -f "${WG_DIR}/client_private.key" ]]; then
    wg genkey | tee "${WG_DIR}/client_private.key" | wg pubkey > "${WG_DIR}/client_public.key"
  fi
  CLIENT_PRIV="$(cat "${WG_DIR}/client_private.key")"
  CLIENT_PUB="$(cat "${WG_DIR}/client_public.key")"
fi
if [[ ! -f "${WG_DIR}/preshared.key" ]]; then
  wg genpsk > "${WG_DIR}/preshared.key"
fi

SERVER_PRIV="$(cat "${WG_DIR}/server_private.key")"
SERVER_PUB="$(cat "${WG_DIR}/server_public.key")"
PSK="$(cat "${WG_DIR}/preshared.key")"

# Strict NAT allowlist: only HTTPS (443) to Angel One SmartAPI CIDRs; drop internal/reserved/IPv6.
TMP_WG="$(mktemp "${WG_DIR}/${WG_IF}.conf.XXXXXX")"
cat >"${TMP_WG}" <<EOF
[Interface]
Address = ${SERVER_TUN_IP}/24
ListenPort = ${WG_PORT}
PrivateKey = ${SERVER_PRIV}
PostUp = iptables -w -C INPUT -p udp --dport ${WG_PORT} -j ACCEPT || iptables -w -I INPUT 1 -p udp --dport ${WG_PORT} -j ACCEPT
PostUp = iptables -w -C INPUT -i ${WG_IF} -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT || iptables -w -I INPUT 2 -i ${WG_IF} -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
PostUp = iptables -w -C INPUT -i ${WG_IF} -j DROP || iptables -w -I INPUT 3 -i ${WG_IF} -j DROP
PostUp = ip6tables -w -C FORWARD -i ${WG_IF} -j DROP || ip6tables -w -I FORWARD 1 -i ${WG_IF} -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 169.254.0.0/16 -j DROP || iptables -w -I FORWARD 1 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 169.254.0.0/16 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 100.64.0.0/10 -j DROP || iptables -w -I FORWARD 2 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 100.64.0.0/10 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 10.0.0.0/8 -j DROP || iptables -w -I FORWARD 3 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 10.0.0.0/8 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 172.16.0.0/12 -j DROP || iptables -w -I FORWARD 4 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 172.16.0.0/12 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 192.168.0.0/16 -j DROP || iptables -w -I FORWARD 5 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 192.168.0.0/16 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 127.0.0.0/8 -j DROP || iptables -w -I FORWARD 6 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 127.0.0.0/8 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 0.0.0.0/8 -j DROP || iptables -w -I FORWARD 7 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 0.0.0.0/8 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 224.0.0.0/4 -j DROP || iptables -w -I FORWARD 8 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 224.0.0.0/4 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 240.0.0.0/4 -j DROP || iptables -w -I FORWARD 9 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 240.0.0.0/4 -j DROP
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[0]} -j ACCEPT || iptables -w -I FORWARD 10 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[0]} -j ACCEPT
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[1]} -j ACCEPT || iptables -w -I FORWARD 11 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[1]} -j ACCEPT
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[2]} -j ACCEPT || iptables -w -I FORWARD 12 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[2]} -j ACCEPT
PostUp = iptables -w -C FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -j DROP || iptables -w -I FORWARD 13 -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -j DROP
PostUp = iptables -w -C FORWARD -o ${WG_IF} -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT || iptables -w -I FORWARD 14 -o ${WG_IF} -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT
PostUp = iptables -w -t nat -C POSTROUTING -s ${CLIENT_TUN_IP}/32 -o ${PRIMARY_NIC} -j MASQUERADE || iptables -w -t nat -A POSTROUTING -s ${CLIENT_TUN_IP}/32 -o ${PRIMARY_NIC} -j MASQUERADE
PostDown = iptables -w -D INPUT -p udp --dport ${WG_PORT} -j ACCEPT || true
PostDown = iptables -w -D INPUT -i ${WG_IF} -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT || true
PostDown = iptables -w -D INPUT -i ${WG_IF} -j DROP || true
PostDown = ip6tables -w -D FORWARD -i ${WG_IF} -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 169.254.0.0/16 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 100.64.0.0/10 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 10.0.0.0/8 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 172.16.0.0/12 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 192.168.0.0/16 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 127.0.0.0/8 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 0.0.0.0/8 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 224.0.0.0/4 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -d 240.0.0.0/4 -j DROP || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[0]} -j ACCEPT || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[1]} -j ACCEPT || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -p tcp --dport 443 -d ${ANGEL_CIDRS[2]} -j ACCEPT || true
PostDown = iptables -w -D FORWARD -i ${WG_IF} -s ${CLIENT_TUN_IP}/32 -j DROP || true
PostDown = iptables -w -D FORWARD -o ${WG_IF} -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT || true
PostDown = iptables -w -t nat -D POSTROUTING -s ${CLIENT_TUN_IP}/32 -o ${PRIMARY_NIC} -j MASQUERADE || true

[Peer]
# TradeJack Windows Laptop
PublicKey = ${CLIENT_PUB}
PresharedKey = ${PSK}
AllowedIPs = ${CLIENT_TUN_IP}/32
EOF
chmod 600 "${TMP_WG}"
mv -f "${TMP_WG}" "${WG_DIR}/${WG_IF}.conf"
systemctl enable --now "wg-quick@${WG_IF}"

CLIENT_CONF="/root/tradejack-mumbai.conf"
rm -f "${CLIENT_CONF}"
TMP_CLI="$(mktemp "/root/tradejack-mumbai.conf.XXXXXX")"
cat >"${TMP_CLI}" <<EOF
[Interface]
PrivateKey = ${CLIENT_PRIV}
Address = ${CLIENT_TUN_IP}/32

[Peer]
PublicKey = ${SERVER_PUB}
PresharedKey = ${PSK}
Endpoint = ${PUBLIC_IPV4}:${WG_PORT}
AllowedIPs = ${ANGEL_ALLOWED_IPS}
PersistentKeepalive = 25
EOF
chmod 600 "${TMP_CLI}"
mv -f "${TMP_CLI}" "${CLIENT_CONF}"

echo ""
echo "================================================================"
echo "TradeJack WireGuard Server Ready!"
echo "  Permanent Static IPv4 : ${PUBLIC_IPV4}"
echo "  WireGuard UDP Port    : ${WG_PORT}"
echo "  Primary NIC           : ${PRIMARY_NIC}"
echo "  Client config written : ${CLIENT_CONF}"
echo "================================================================"
echo "NEXT STEPS:"
echo "  1. Ensure Oracle VCN Security List allows INGRESS UDP ${WG_PORT} from 0.0.0.0/0."
echo "  2. Copy ${CLIENT_CONF} privately to your Windows laptop (DELETE after importing)."
echo "  3. Import it into WireGuard for Windows and click Activate."
echo "  4. Update smartapi.angelone.in/new/apps Primary Static IP -> ${PUBLIC_IPV4}"
echo "  5. Update D:\\AlgoTrader\\.env ANGEL_STATIC_IPV4=${PUBLIC_IPV4}"
echo ""
wg show "${WG_IF}"
