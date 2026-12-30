const test = require('node:test');
const assert = require('node:assert/strict');
const {schedule, clock, budgetLabel} = require('../ai_router/timing.js');
const options = {start: 600, deadline: 720, speed: 5, pause: 20, kind: ''};
const route = {km: '8', up: '100'};
const stop = (km, up, kind = 'bench') => ({km: String(km), up: String(up), kind});

test('prefers a stop near halfway by effort and adds a single break after arrival', () => {
  const stops = [stop(3.6, 100), stop(3.6, 100, 'pub'), stop(4, 100), stop(6, 100)];
  const plan = schedule(route, stops, options);
  assert.equal(plan.choice, 0);
  assert.equal(plan.finish, 726);
  assert.equal(plan.margin, -6);
  assert.deepEqual(plan.arrivals.map(clock), ['10:53','10:53','11:18','11:42']);
  assert.equal(schedule(route, stops, {...options, kind: 'pub'}).choice, 1);
});

test('does not select nearby, unsuitable, missing or outlying stops', () => {
  const stops = [stop(1, 0), stop(4, 50, ''), stop(4, 50, 'toilets'), stop(7, 100)];
  const plan = schedule(route, stops, options);
  assert.equal(plan.choice, -1);
  assert.equal(plan.arrivals[1], null);
  assert.equal(plan.breakAt, 653);
  assert.equal(plan.arrivals[3], 714);
  assert.equal(schedule({...route, up: ''}, stops, options), null);
});

test('no break, custom pace and a finish crossing midnight', () => {
  const plan = schedule(route, [stop(4, 50)], {...options, speed: 4, start: 1390, pause: 0});
  assert.equal(plan.choice, -1);
  assert.equal(plan.minutes, 130);
  assert.equal(clock(plan.finish), '01:20 next day');
  assert.equal(plan.margin, null);
  assert.equal(clock(plan.arrivals[0]), '00:15 next day');
});

test('conservative finish margin, including exact deadline and fractions', () => {
  const walk = km => schedule({km,up:0},[],options);
  assert.equal(walk(8.4).margin, -1);
  assert.equal(walk(8.3).margin, 0);
  assert.equal(walk(8).margin, 4);
  assert.equal(schedule(route, [], {...options, deadline:null}).margin, null);
});

test('break can use a later pass without delaying the first encounter', () => {
  const twice = {...stop(.5, 10), again: '[[3.9,60],[7,90]]'};
  const plan = schedule(route, [twice, stop(5, 70)], options);
  assert.equal(plan.choice, 0);
  assert.equal(plan.breakKm, 3.9);
  assert.equal(clock(plan.breakAt), '10:53');
  assert.deepEqual(plan.arrivals.map(clock), ['10:07','11:27']);
});

test('simulated breaks show remaining time even without a clock deadline', () => {
  const plan = schedule(route, [], {...options, deadline:null});
  const used = plan.minutes + options.pause;
  assert.equal(budgetLabel(used, 130), '126 min total · 4 min spare');
  assert.equal(budgetLabel(used, 126), '126 min total · at limit');
  assert.equal(budgetLabel(used, 120), '126 min total · 6 min over budget');
});
