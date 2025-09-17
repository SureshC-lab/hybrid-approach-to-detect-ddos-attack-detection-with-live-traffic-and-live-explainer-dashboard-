# -*- coding: utf-8 -*-
from pox.core import core
import pox.openflow.libopenflow_01 as of
from pox.lib.packet.ethernet import ethernet
from pox.lib.packet.ipv4 import ipv4
from pox.lib.packet.ipv6 import ipv6
from pox.lib.packet.tcp import tcp
from pox.lib.packet.udp import udp
from pox.lib.packet.icmpv6 import icmpv6
import os, csv, time

log = core.getLogger()

LOG_DIR  = "/home/suresh/traffic_logs"
os.makedirs(LOG_DIR, exist_ok=True)
CSV_PATH = os.path.join(LOG_DIR, "live_traffic.csv")

HEADER = ["ts","dpid","in_port","eth_type","ip_proto",
          "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length"]

def _writer():
    f = open(CSV_PATH, "a", newline="", buffering=1)  # line-buffered
    return f, csv.writer(f)

if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(HEADER)
_csv_f, _csv_w = _writer()

def _w(row):
    try:
        _csv_w.writerow(row)
    except Exception as e:
        log.error("CSV write failed: %s", e)

def _pkt_out_flood(event):
    po = of.ofp_packet_out()
    po.data = event.ofp
    po.in_port = event.port
    po.actions.append(of.ofp_action_output(port=of.OFPP_FLOOD))
    event.connection.send(po)

def _handle_ConnectionUp(event):
    log.info("my_ddos_controller: IPv4+IPv6 logging; flooding (no catch-all flows)")

def _handle_PacketIn(event):
    try:
        pkt = event.parsed
        if not pkt:
            return

        now = time.time()
        raw = getattr(event.ofp, "data", None)
        length = len(raw) if raw is not None else 0

        eth = pkt if isinstance(pkt, ethernet) else None
        eth_type = int(eth.type) if eth else 0
        src_mac  = str(eth.src) if eth else ""
        dst_mac  = str(eth.dst) if eth else ""

        ip_proto = 0
        src_ip = dst_ip = ""
        src_port = dst_port = 0

        ip4 = pkt.find(ipv4)
        if isinstance(ip4, ipv4):
            ip_proto = int(ip4.protocol)
            src_ip, dst_ip = str(ip4.srcip), str(ip4.dstip)
            t = pkt.find(tcp)
            if isinstance(t, tcp):
                src_port, dst_port = int(t.srcport), int(t.dstport)
            else:
                u = pkt.find(udp)
                if isinstance(u, udp):
                    src_port, dst_port = int(u.srcport), int(u.dstport)

            _w([now, event.dpid, event.port, eth_type, ip_proto,
                src_mac, dst_mac, src_ip, dst_ip, src_port, dst_port, length])
            _pkt_out_flood(event); return

        ip6h = pkt.find(ipv6)
        if isinstance(ip6h, ipv6):
            src_ip, dst_ip = str(ip6h.srcip), str(ip6h.dstip)
            t = pkt.find(tcp)
            if isinstance(t, tcp):
                ip_proto = 6
                src_port, dst_port = int(t.srcport), int(t.dstport)
            else:
                u = pkt.find(udp)
                if isinstance(u, udp):
                    ip_proto = 17
                    src_port, dst_port = int(u.srcport), int(u.dstport)
                else:
                    ic = pkt.find(icmpv6)
                    ip_proto = 58 if isinstance(ic, icmpv6) else 0

            _w([now, event.dpid, event.port, eth_type, ip_proto,
                src_mac, dst_mac, src_ip, dst_ip, src_port, dst_port, length])
            _pkt_out_flood(event); return

        _w([now, event.dpid, event.port, eth_type, 0,
            src_mac, dst_mac, "", "", 0, 0, length])
        _pkt_out_flood(event)

    except Exception as e:
        log.exception("PacketIn error: %s", e)

def launch():
    core.openflow.addListenerByName("ConnectionUp", _handle_ConnectionUp)
    core.openflow.addListenerByName("PacketIn",     _handle_PacketIn)