import json
import math

VERSION = 1

def encode(kind, trial, **fields):
    return json.dumps(dict(version=VERSION, kind=kind, trial=trial, **fields), allow_nan=False, separators=(',', ':')).encode('utf-8')

def decode(data):
    p = json.loads(data)
    if not isinstance(p, dict) or p.get('version') != VERSION or not isinstance(p.get('kind'), str) or not isinstance(p.get('trial'), int):
        raise ValueError('invalid protocol packet')
    return p

def drain(receiver):
    while receiver.getQueueLength():
        data = receiver.getString()
        receiver.nextPacket()
        yield decode(data)

def tick(robot, dt):
    return round(robot.getTime()/dt)

def validate_sample(p, expected):
    if p['seq'] != expected or len(p['ps']) != 8 or len(p['gs']) != 3 or len(p['wheels']) != 2:
        raise ValueError('invalid telemetry sequence or shape')
    if not all(math.isfinite(x) for x in p['ps']+p['gs']+p['wheels']) or any(abs(x)>6.28+1e-9 for x in p['wheels']):
        raise ValueError('invalid telemetry values')
