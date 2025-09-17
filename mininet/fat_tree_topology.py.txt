#!/usr/bin/env python3
# Minimal fat-tree-ish topo: 4 hosts, core-agg-edge layers (total 5 switches)

from mininet.topo import Topo

class MyFatTree(Topo):
    def build(self):
        # Core
        s_core = self.addSwitch('s1')
        # Agg
        s_agg1 = self.addSwitch('s2')
        s_agg2 = self.addSwitch('s3')
        # Edge
        s_edge1 = self.addSwitch('s4')
        s_edge2 = self.addSwitch('s5')

        # Core <-> Agg
        self.addLink(s_core, s_agg1)
        self.addLink(s_core, s_agg2)

        # Agg <-> Edge
        self.addLink(s_agg1, s_edge1)
        self.addLink(s_agg1, s_edge2)
        self.addLink(s_agg2, s_edge1)
        self.addLink(s_agg2, s_edge2)

        # Hosts
        h1 = self.addHost('h1')
        h2 = self.addHost('h2')
        h3 = self.addHost('h3')
        h4 = self.addHost('h4')

        # Edge <-> Hosts
        self.addLink(h1, s_edge1)
        self.addLink(h2, s_edge1)
        self.addLink(h3, s_edge2)
        self.addLink(h4, s_edge2)

topos = { 'mytopo': (lambda: MyFatTree()) }