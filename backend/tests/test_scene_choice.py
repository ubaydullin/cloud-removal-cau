"""Run from backend/:  python -m tests.test_scene_choice"""
from datetime import datetime

from services.gee_service import _pick_prior, _pick_reference


def scene(day, cloud):
    return {'id': day, 'date': datetime.fromisoformat(day + 'T06:00'), 'cloud': cloud}


def main():
    target = datetime(2026, 5, 20, 6)
    scenes = [scene('2026-01-01', 0), scene('2026-05-10', 0), scene('2026-05-15', .3), scene('2026-05-20', 0),
              scene('2026-05-25', .4), scene('2026-05-28', 0)]
    prior = _pick_prior(scenes, target)
    assert prior['id'] == '2026-05-10'                    # not the cloudy 15th, not the target day
    assert _pick_reference(scenes, target, prior)['id'] == '2026-05-28'      # never the prior's day
    assert _pick_prior(scenes[:1], target) is None        # too old
    city = [scene('2026-05-01', .04), scene('2026-05-12', .045), scene('2026-05-15', .12)]
    assert _pick_prior(city, target)['id'] == '2026-05-12'     # roofs look like 4 % cloud on every date
    assert _pick_prior([scene('2026-05-15', .8)], target) is None
    assert _pick_prior([scene('2026-04-18', 0), scene('2026-05-18', .02)], target)['id'] == '2026-05-18'   # fresh wins
    assert _pick_reference([scene('2026-05-20', 0)], target, None) is None
    print('ok')


if __name__ == '__main__':
    main()
