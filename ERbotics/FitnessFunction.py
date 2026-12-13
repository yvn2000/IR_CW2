
import math
from MazeGeometry import clip


class FitnessFunction:
    """calculates trial fitness and aggregates performance across both mazes"""

    def __init__(
        self,
        variant='F4',
        alpha=.5,
        beta=.5,
        weights=(100, 20, 10, 10, 10, 10),
        rotation_allow=2 * math.pi,
        rotation_cap=8 * math.pi,
        rotation_weight=10,
        contact_hit_weight=0
    ):
        """initializes the fitness variant, reward weights and penalty configuration"""

        #validate the fitness variant, weighting coefficients and component weights
        if (
            variant not in ('F1', 'F2', 'F3', 'F4', 'F5')
            or not 0 <= alpha <= 1
            or not 0 <= beta <= 1
            or len(weights) != 6
            or any(not math.isfinite(w) or w < 0 for w in weights)
        ):
            raise ValueError('invalid fitness configuration')

        if (
            not math.isfinite(contact_hit_weight)
            or contact_hit_weight < 0
        ):
            raise ValueError('invalid contact hit weight')

        self.contact_hit_weight = contact_hit_weight

        self.variant = variant
        self.alpha = alpha
        self.beta = beta
        self.weights = tuple(weights)

        #validate the permitted rotation range and excessive rotation penalty
        if (
            not all(
                math.isfinite(v)
                for v in (rotation_allow, rotation_cap, rotation_weight)
            )
            or not 0 <= rotation_allow < rotation_cap
            or rotation_weight < 0
        ):
            raise ValueError('invalid rotation penalty')

        self.rotation_allow = rotation_allow
        self.rotation_cap = rotation_cap
        self.rotation_weight = rotation_weight

    #reward success and progress while discouraging wrong turns, wall contacts and failure
    def score(self, m):
        """calculates the weighted fitness and individual components of a completed trial"""

        #only completed trials with recognized outcomes can receive a fitness score
        if m['reason'] not in ('success', 'wrong_goal', 'timeout'):
            raise ValueError('trial not valid or not finished')

        #ensure all required numerical measurements contain finite values
        for k in (
            'elapsed',
            'limit',
            'max_progress',
            'final_progress',
            'contact_seconds',
            'behavior'
        ):
            if not math.isfinite(m[k]):
                raise ValueError('nonfinite metric')

        #reject measurements that fall outside their permitted boundaries
        if (
            m['limit'] <= 0
            or m['elapsed'] < 0
            or not 0 <= m['contact_seconds'] <= m['elapsed'] + 1e-9
            or not 0 <= m['final_progress'] <= m['max_progress'] <= 1
            or not 0 <= m['behavior'] <= 1
        ):
            raise ValueError('invalid metric bounds')

        #represent successful navigation using a binary indicator
        s = int(m['reason'] == 'success')

        #combine best and final progress so repeated movement cannot accumulate unlimited reward
        p = (
            1. if s
            else self.alpha * m['max_progress']
            + (1 - self.alpha) * m['final_progress']
        )

        #only successful trials earn a speed bonus
        e = s * clip(1 - m['elapsed'] / m['limit'])

        #normalize contact duration by the fixed trial limit to avoid rewarding prolonged trials
        c = clip(m['contact_seconds'] / m['limit'])

        #a recoverable wrong branch is less costly than reaching the wrong goal
        w = (
            1. if m['reason'] == 'wrong_goal'
            else .25 * bool(m['wrong_turn'])
        )

        #apply a failure indicator to unsuccessful trials
        u = 1 - s

        #select the shaping reward according to the configured fitness variant
        shaping = (
            0. if self.variant == 'F1'
            else m['behavior'] if self.variant == 'F2'
            else p
        )

        #only f4 and f5 include the efficiency reward
        values = (
            s,
            shaping,
            e if self.variant in ('F4', 'F5') else 0.,
            -c,
            -w,
            -u
        )

        #multiply each fitness component by its corresponding weight
        terms = [
            a * b
            for a, b in zip(self.weights, values)
        ]

        r = 0.

        #penalize excessive accumulated rotation to discourage spinning
        if self.variant == 'F5':
            if (
                not math.isfinite(m['rotation'])
                or m['rotation'] < 0
            ):
                raise ValueError('invalid rotation')

            #normalize rotation beyond the permitted allowance
            r = clip(
                (m['rotation'] - self.rotation_allow)
                / (self.rotation_cap - self.rotation_allow)
            )

            terms.append(-self.rotation_weight * r)

        #the selected run also penalizes any detected wall contact regardless of duration
        if self.contact_hit_weight:
            terms.append(
                -self.contact_hit_weight * int(m['contact_seconds'] > 0)
            )

        #return the total fitness alongside its individual components for analysis
        return dict(
            R=r,
            fitness=sum(terms),
            S=s,
            P=p,
            E=e,
            C=c,
            W=w,
            U=u,
            B=m['behavior'],
            terms=terms
        )

    #give the weaker maze extra weight so evolution cannot easily specialize in just one maze
    def aggregate(self, a, b):
        """combines the mean fitness of both mazes with additional weight on the weaker maze"""

        #both mazes must contain at least one valid fitness measurement
        if (
            not a
            or not b
            or not all(math.isfinite(v) for v in (*a, *b))
        ):
            raise ValueError('invalid maze scores')

        #calculate the mean fitness across repetitions for each maze
        a, b = sum(a) / len(a), sum(b) / len(b)

        return (
            (1 - self.beta) * (a + b) / 2
            + self.beta * min(a, b)
        )
