"""Builds the 4-way intersection and generates demand files from our own script."""
import os, subprocess, random, zlib
from config import *

def build_network(force=False):
    if os.path.exists(NET_FILE) and not force:
        return NET_FILE
    L = 200
    nodes = f"""<nodes>
 <node id="C" x="0" y="0" type="traffic_light"/>
 <node id="nN" x="0" y="{L}"/><node id="nS" x="0" y="-{L}"/>
 <node id="nE" x="{L}" y="0"/><node id="nW" x="-{L}" y="0"/>
</nodes>"""
    edges = ""
    for a in APPROACHES:
        edges += f' <edge id="{a}_in" from="n{a}" to="C" numLanes="2" speed="13.9"/>\n'
        edges += f' <edge id="{a}_out" from="C" to="n{a}" numLanes="2" speed="13.9"/>\n'
    open(os.path.join(NET_DIR, "i.nod.xml"), "w").write(nodes)
    open(os.path.join(NET_DIR, "i.edg.xml"), "w").write(f"<edges>\n{edges}</edges>")
    subprocess.run([os.path.join(BIN, "netconvert"),
                    "-n", os.path.join(NET_DIR, "i.nod.xml"),
                    "-e", os.path.join(NET_DIR, "i.edg.xml"),
                    "-o", NET_FILE, "--no-warnings"], check=True)
    return NET_FILE

# destination for (origin, turn): origin travels toward centre; compass logic
_LEFT  = {"N": "E", "S": "W", "E": "S", "W": "N"}
_RIGHT = {"N": "W", "S": "E", "E": "N", "W": "S"}
_STRAIGHT = {"N": "S", "S": "N", "E": "W", "W": "E"}

def route_file(pattern, seed):
    """Poisson arrivals per approach, rate changes per third of the horizon."""
    path = os.path.join(NET_DIR, f"routes_{pattern}_{seed}.rou.xml")
    if os.path.exists(path):
        return path
    rng = random.Random(seed * 7919 + zlib.crc32(pattern.encode()) % 1000)
    veh = []
    for a in APPROACHES:
        t, k = 0.0, 0
        while t < HORIZON:
            seg = min(int(t // (HORIZON / 3)), 2)
            rate = PATTERNS[pattern][a][seg] / 3600.0
            t += rng.expovariate(rate)
            if t >= HORIZON: break
            turn = rng.choices(list(TURN_PROBS), weights=list(TURN_PROBS.values()))[0]
            dest = {"straight": _STRAIGHT, "left": _LEFT, "right": _RIGHT}[turn][a]
            veh.append((t, f'<vehicle id="{a}_{k}" depart="{t:.2f}" departLane="best">'
                           f'<route edges="{a}_in {dest}_out"/></vehicle>'))
            k += 1
    veh.sort(key=lambda x: x[0])
    xml = ('<routes>\n<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5"/>\n'
           + "\n".join(v.replace("<vehicle", '<vehicle type="car"', 1) for _, v in veh)
           + "\n</routes>")
    open(path, "w").write(xml)
    return path

if __name__ == "__main__":
    print(build_network(force=True))
    print(route_file("medium", 1))
