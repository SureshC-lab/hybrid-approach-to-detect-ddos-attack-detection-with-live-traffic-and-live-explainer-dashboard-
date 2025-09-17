# POX 0.7.x module — logs packet summaries to CSV for the RF pipeline
# Output: /home/suresh/traffic_logs/rf_logs/live_traffic.csv
#
# Columns:
# ts, dpid, in_port, eth_type, ip_proto,
# src_mac, dst_mac, src_ip, dst_ip, src_port, dst_port, length

from pox.core import core
import pox.openflow.libopenflow_01 as of
from pox.lib.packet.ethernet import ethernet
from pox.lib.packet.ipv4 import ipv4
from pox.lib.packet.tcp import tcp
from pox.lib.packet.udp import udp
from pox.lib.packet.icmp import icmp
from pox.lib.addresses import EthAddr, IPAddr

import os, csv, time

log = core.getLogger()

# ----------------- RF logging paths -----------------
RF_LOG_DIR = os.path.expanduser("/home/suresh/traffic_logs/rf_logs")
CSV_PATH   = os.path.join(RF_LOG_DIR, "live_traffic.csv")

CSV_HEADER = [
  "ts","dpid","in_port","eth_type","ip_proto",
  "src_mac","dst_mac","src_ip","dst_ip","src_port","dst_port","length"
]

def _ensure_log_ready():
  """Create directory and CSV header if needed."""
  try:
    if not os.path.isdir(RF_LOG_DIR):
      os.makedirs(RF_LOG_DIR)
    if (not os.path.exists(CSV_PATH)) or os.path.getsize(CSV_PATH) == 0:
      with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(CSV_HEADER)
      try:
        os.chmod(CSV_PATH, 0o666)  # so other processes can append/tail
      except Exception:
        pass
  except Exception as e:
    log.error("Failed to prepare CSV: %s", e)

def _append_row(row):
  try:
    with open(CSV_PATH, "a", newline="") as f:
      csv.writer(f).writerow(row)
  except Exception as e:
    log.error("CSV write failed: %s", e)

# ----------------- Packet handling -----------------

class _Logger (object):
  def __init__(self, connection):
    self.connection = connection
    connection.addListeners(self)

  def _handle_PacketIn(self, event):
    try:
      pkt = event.parsed if event.parsed else ethernet(event.ofp.data)
      in_port = event.port if hasattr(event, "port") else event.ofp.in_port

      ts = time.time()
      dpid = self.connection.dpid

      # defaults
      eth_type = int(pkt.type) if pkt and hasattr(pkt, "type") else 0
      ip_proto = 0
      src_mac  = str(pkt.src) if pkt and hasattr(pkt, "src") else ""
      dst_mac  = str(pkt.dst) if pkt and hasattr(pkt, "dst") else ""
      src_ip = dst_ip = ""
      src_port = dst_port = 0
      length = len(event.ofp.data) if event.ofp and event.ofp.data else 0

      # dig into payloads
      ip4 = pkt.find('ipv4')
      if isinstance(ip4, ipv4):
        ip_proto = int(ip4.protocol)
        src_ip   = str(ip4.srcip)
        dst_ip   = str(ip4.dstip)

        if ip_proto == ipv4.PROTOCOL_TCP:
          t = ip4.payload
          if isinstance(t, tcp):
            src_port = int(t.srcport)
            dst_port = int(t.dstport)
        elif ip_proto == ipv4.PROTOCOL_UDP:
          u = ip4.payload
          if isinstance(u, udp):
            src_port = int(u.srcport)
            dst_port = int(u.dstport)
        elif ip_proto == ipv4.PROTOCOL_ICMP:
          # leave ports 0 for ICMP
          pass

      row = [
        "{:.6f}".format(ts), dpid, int(in_port), eth_type, ip_proto,
        src_mac, dst_mac, src_ip, dst_ip, src_port, dst_port, length
      ]
      _append_row(row)

    except Exception as e:
      log.error("PacketIn logging error: %s", e)

def _handle_ConnectionUp (event):
  log.info("Switch %s connected", event.dpid)
  _Logger(event.connection)

# ----------------- POX entry point -----------------

def launch():
  """
  Starts the logger. Use with:
    ./pox.py log.level --DEBUG openflow.of_01 --port=6633 my_ddos_controller
  """
  _ensure_log_ready()
  core.openflow.addListenerByName("ConnectionUp", _handle_ConnectionUp)
  log.info("my_ddos_controller ready; logging to %s", CSV_PATH)