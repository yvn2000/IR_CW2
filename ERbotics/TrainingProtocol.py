
import json
import math


#identify the protocol version shared by the robot controller and supervisor
VERSION = 1


def encode(kind, trial, **fields):
    """encodes a protocol packet into utf-8 bytes for transmission"""

    #include the protocol version, message type and trial identifier in every packet
    return json.dumps(
        dict(
            version=VERSION,
            kind=kind,
            trial=trial,
            **fields
        ),
        allow_nan=False,
        separators=(',', ':')
    ).encode('utf-8')


def decode(data):
    """decodes a received packet and validates its required protocol fields"""

    p = json.loads(data)

    #reject packets with an incompatible version or invalid identifying fields
    if (
        not isinstance(p, dict)
        or p.get('version') != VERSION
        or not isinstance(p.get('kind'), str)
        or not isinstance(p.get('trial'), int)
    ):
        raise ValueError('invalid protocol packet')

    return p


def drain(receiver):
    """retrieves and decodes all currently queued receiver packets"""

    while receiver.getQueueLength():
        data = receiver.getString()

        #remove the current packet from the queue before processing the next one
        receiver.nextPacket()

        yield decode(data)


def tick(robot, dt):
    """converts the current simulation time into a discrete timestep index"""

    return round(robot.getTime() / dt)


def validate_sample(p, expected):
    """validates the sequence, dimensions and numerical values of a telemetry sample"""

    #ensure telemetry arrives in the expected order and contains all required readings
    if (
        p['seq'] != expected
        or len(p['ps']) != 8
        or len(p['gs']) != 3
        or len(p['wheels']) != 2
    ):
        raise ValueError('invalid telemetry sequence or shape')

    #reject nonfinite readings and wheel commands exceeding the permitted motor speed
    if (
        not all(
            math.isfinite(x)
            for x in p['ps'] + p['gs'] + p['wheels']
        )
        or any(
            abs(x) > 6.28 + 1e-9
            for x in p['wheels']
        )
    ):
        raise ValueError('invalid telemetry values')
