// Inlined in saved reports. Distances are in km and ascent is in metres.
function clock(minutes) {
  const time = Math.round(minutes);
  const pad = n => String(n).padStart(2, '0');
  return pad(Math.floor(time / 60) % 24) + ':' + pad(time % 60) + (time >= 1440 ? ' next day' : '');
}

function budgetLabel(used, limit) {
  const remaining = limit - used;
  const difference = remaining < 0 ? -remaining + ' min over budget' :
    remaining === 0 ? 'at limit' : remaining + ' min spare';
  return used + ' min total · ' + difference;
}

function schedule(route, stops, {speed, pause, kind, start, deadline}) {
  if (route.up === '') return null;
  const travel = point => Number(point.km) * 60 / speed + Number(point.up) / 10;
  const walk = travel(route);
  const half = walk / 2;
  const allowed = ['bench', 'picnic_site', 'viewpoint', 'cafe', 'pub', 'shelter'];
  let choice = -1, at = half, breakKm = null;
  // Only suggest connected stops in the middle half by walking time.
  const arrivals = stops.map((stop, i) => {
    if (!stop.kind || stop.up === '') return null;
    const eligible = pause && (kind ? stop.kind === kind : allowed.includes(stop.kind));
    if (eligible) {
      const later = stop.again ? JSON.parse(stop.again) : [];
      for (const [km, up] of [[stop.km, stop.up], ...later]) {
        const t = travel({km, up});
        if (t >= walk / 4 && t <= 3 * walk / 4 &&
            (choice < 0 || Math.abs(t - half) < Math.abs(at - half))) {
          choice = i;
          at = t;
          breakKm = Number(km);
        }
      }
    }
    return travel(stop);
  });
  // Round up the total so a fraction of a minute over budget never looks on time.
  const minutes = Math.ceil(walk - 1e-9);
  const finish = start + minutes + pause;
  return {
    minutes, choice, finish, breakKm, breakAt: start + at,
    margin: deadline === null || deadline < start ? null : deadline - finish,
    arrivals: arrivals.map(t => t === null ? null : start + t + (t > at ? pause : 0))
  };
}

if (typeof module !== 'undefined') module.exports = {schedule, clock, budgetLabel};
