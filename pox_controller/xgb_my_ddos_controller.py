# -*- coding: utf-8 -*-
# Logs IPv4 & IPv6 TCP/UDP/ICMP(v4/v6) -> /home/suresh/traffic_logs/xgb_logs/live_traffic.csv
from pox.core import core
import pox.openflow.libopenflow_01 as of
from pox.lib.packet.ethernet import ethernet
from pox.lib.packet.ipv4 import ipv4
from pox.lib.packet.ipv6 import ipv6
from pox.lib.packet.tcp import tcp
from pox.lib.packet.udp import udp
from pox.lib.packet.icmp import icmp
from pox.lib.packet.icmpv6 import icmpv6
import os, csv, time

log = core.getLogger()

LOG_DIR  = "/home/suresh/traffic_logs"
XGB_DIR  = os.path.join(LOG_DIR, "xgb_logs")
os.makedirs(XGB_DIR, exist_ok=True)
CSV_PATH = os.path.join(XGB_DIR, "live_traffic.csv")

HEADER = ["ts","dpid","in_port","eth_type","ip_proto",
          "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length",
          "Protocol_ICMP","Protocol_TCP","Protocol_UDP"]

def _ensure_csv():
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(HEADER)

def _append_row(row):
    with open(CSV_PATH, "a", newline="") as f:
        csv.writer(f).writerow(row)

def _packet_in(event):
    pkt = event.parsed
    if not pkt.parsed:
        return

    et = pkt.type

    # -------- IPv4 --------
    if et == ethernet.IP_TYPE:  # 0x0800
        ip4 = pkt.find('ipv4')
        if ip4 is None: return
        proto = ip4.protocol  # 1=ICMPv4, 6=TCP, 17=UDP
        if proto not in (ipv4.ICMP_PROTOCOL, ipv4.TCP_PROTOCOL, ipv4.UDP_PROTOCOL):
            return

        src_ip, dst_ip = str(ip4.srcip), str(ip4.dstip)
        src_port = dst_port = 0
        if proto == ipv4.TCP_PROTOCOL:
            t = pkt.find('tcp');  src_port = int(t.srcport) if t else 0;  dst_port = int(t.dstport) if t else 0
        elif proto == ipv4.UDP_PROTOCOL:
            u = pkt.find('udp');  src_port = int(u.srcport) if u else 0;  dst_port = int(u.dstport) if u else 0

        is_icmp = 1 if proto == ipv4.ICMP_PROTOCOL else 0
        prot_tcp = 1 if proto == 6 else 0
        prot_udp = 1 if proto == 17 else 0

    # -------- IPv6 --------
    elif et == ethernet.IPV6_TYPE:  # 0x86DD
        ip6 = pkt.find('ipv6')
        if ip6 is None: return

        # Don't trust "next header" because of extension headers—detect actual L4:
        t = pkt.find('tcp')
        u = pkt.find('udp')
        i6 = pkt.find('icmpv6')

        if t:
            proto = 6
        elif u:
            proto = 17
        elif i6:
            proto = 58  # ICMPv6
        else:
            return  # not TCP/UDP/ICMPv6 (likely only extension headers)

        src_ip, dst_ip = str(ip6.srcip), str(ip6.dstip)
        src_port = int(t.srcport) if t else (int(u.srcport) if u else 0)
        dst_port = int(t.dstport) if t else (int(u.dstport) if u else 0)

        is_icmp = 1 if i6 else 0
        prot_tcp = 1 if t else 0
        prot_udp = 1 if u else 0

    else:
        # Skip non-IP (LLDP/ARP/others)
        return

    length = int(len(pkt))

    row = [
        time.time(),
        event.dpid,
        event.port,
        et,
        proto,
        str(pkt.src),
        str(pkt.dst),
        src_ip, dst_ip, src_port, dst_port, length,
        is_icmp, prot_tcp, prot_udp
    ]
    try:
        _append_row(row)
    except Exception as e:
        log.error("CSV write failed: %s", e)

def launch():
    _ensure_csv()
    core.openflow.addListenerByName("PacketIn", _packet_in)
    log.info("POX logger (IPv4+IPv6 TCP/UDP/ICMP) -> %s", CSV_PATH)
