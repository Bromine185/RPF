"""Every adjustable number lives here. Nothing is fitted to Indian conditions."""
from dataclasses import dataclass, field


@dataclass
class People:
    speed_mean: float = 1.34      # m/s, Weidmann free speed (seen second-hand)
    speed_sd: float = 0.25        # m/s, NOT confirmed against the source
    member_speed_sd: float = 0.05 # m/s, spread inside one group (guess)
    diameter_mean: float = 0.35   # m, circle of about 0.095 m2, as in the threshold report
    diameter_sd: float = 0.02     # m (guess)
    mass: float = 80.0            # kg, Helbing, Farkas & Vicsek 2000
    group_poisson_mean: float = 1.0  # size = 1 + Poisson(this), capped
    group_max: int = 14


@dataclass
class Forces:
    """Social force model. tau, B, k, kappa: Helbing, Farkas & Vicsek 2000.

    The published model on its own FAILED validation: people kept walking at
    1.33 m/s at 7 people/m2. The first three changes fixed that, chosen to match published
    experiments (see validate.py), never to produce crushes:
      A        2000 -> 200, so waiting crowds can pack as tightly as observed
      headway  slow down when someone is close ahead
      sidestep steer round people closing in, which lets lanes form
    Two-way crowds then locked up for good at a gap, which real ones almost never
    do: people face to face each waited for the other. Two more changes fixed that:
      follow_oncoming  off: only people going your way count as 'someone ahead'
      turn             people turn their shoulders to squeeze past each other
    At the head of station stairs people cross at every angle, and those crossing waited for each
    other for good in the same way. There only people within 60 degrees of your way are followed:
      same_way         without it the 2 m subway stairs all but closed to one direction
    """
    tau: float = 0.5
    A: float = 200.0
    B: float = 0.08
    k: float = 1.2e5
    kappa: float = 2.4e5
    anisotropy: float = 1.0       # 1 = people behind count as much as people ahead
    headway: float = 0.5          # s; time gap kept to the person ahead (0 = off)
    sidestep: float = 2.0         # 1/s; steer round people closing in from ahead (0 = off)
    follow_oncoming: bool = False # True: also slow down for oncoming people, which locks crowds up
    same_way: float = 0.5         # station: cosine of the widest angle at which someone goes your way, 60 degrees (guess)
    turn: float = 0.75            # body width towards oncoming people, as a share (1 = off); about chest depth (guess)
    cohesion: float = 1.0         # 1/s2, pull towards the group's shape (guess)
    cohesion_max: float = 1.0     # m/s2, so groups stretch and squeeze (guess)
    noise: float = 0.1            # m/s2, breaks perfect symmetry (guess)
    cutoff: float = 2.0           # m, centre-to-centre interaction range
    max_speed: float = 3.0        # m/s


@dataclass
class Release:
    """One end. All values are guesses."""
    trickle_groups_per_min: float = 20.0
    bursts_per_min: float = 0.2
    burst_groups: float = 150.0   # mean groups in a burst (Poisson)
    burst_duration: float = 60.0  # s
    trains: int = 0               # extra bursts that come exactly once, starting in the first minute


@dataclass
class Labels:
    """Working rule from 'reports/Crowd crush threshold evidence.md'."""
    density_radius: float = 1.0   # m. Changing it invalidates crush_density
    crush_density: float = 6.0
    severe_density: float = 8.0
    end_density: float = 5.0
    patch_link: float = 1.0
    patch_area: float = 3.0
    breakdown_ratio: float = 0.5
    reference_capacity: float = 40.0  # people/min/m, deck placeholder
    stair_capacity: float = 38.0      # people/min/m, used on stairs in branching layouts
    flow_window: float = 60.0
    persist: float = 30.0
    severe_persist: float = 60.0
    zone_area: float = 10.0
    congested_density: float = 2.0
    critical_density: float = 4.0


@dataclass
class Config:
    people: People = field(default_factory=People)
    forces: Forces = field(default_factory=Forces)
    left: Release = field(default_factory=Release)
    right: Release = field(default_factory=Release)
    labels: Labels = field(default_factory=Labels)
    edge_radius: float = 1.0      # m, graph links only; separate from density_radius
    dt: float = 0.01              # s; checks give the same results at 0.005
    save_every: float = 1.0       # s between graphs
    seed: int = 0
