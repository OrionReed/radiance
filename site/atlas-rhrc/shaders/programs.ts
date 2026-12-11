import { CLOSE_THRESHOLD, touched } from './header';
import { cellsShader, rangeShader, scanShader } from './candidates';
import { baseRayShaders, overlapShaders } from './crossings';
import { faceUpShader, upShader } from './up';
import { faceTableShader } from './face-table';
import { applyShader, bounceShader, landingSourceShader, residualShader, sumShader } from './bounces';
import { depositShader, faceDownShader, gatherAdjointShader, outgoingShader } from './face-light';
import { downShader, indexMapShader, pixelShader, topShader } from './down';

export function programs(
  N: number,
  closeBounces: boolean,
  adjointGather: boolean,
): Record<string, { code: string; bindings: number[]; entry: string }> {
  const scan = scanShader(N),
    range = rangeShader(N),
    baseRay = baseRayShaders(N),
    overlap = overlapShaders(N),
    bounce = bounceShader(N, closeBounces);
  const all: Record<string, [string, string]> = {
    cells: [cellsShader(N), 'buildCells'],
    scan1: [scan, 'scan1'],
    scan2: [scan, 'scan2'],
    scan3: [scan, 'scan3'],
    ranges: [range, 'ranges'],
    writeCandidates: [range, 'writeCandidates'],
    indexMap: [indexMapShader(N), 'buildIndexMap'],
    baseRaysA: [baseRay, 'baseRaysA'],
    baseRaysB: [baseRay, 'baseRaysB'],
    baseRaysC: [baseRay, 'baseRaysC'],
    cutBaseRays: [baseRay, 'cutBaseRays'],
    overlapA: [overlap, 'overlapA'],
    overlapB: [overlap, 'overlapB'],
    overlapC: [overlap, 'overlapC'],
    up: [upShader(N), 'up'],
    faceUp: [faceUpShader(N), 'faceUp'],
    faceTable: [faceTableShader(N, closeBounces, adjointGather), 'faceTable'],
    landingSource: [landingSourceShader(N, adjointGather), 'landingSource'],
    bounce: [bounce, 'bounce'],
    outgoing: [outgoingShader(N, adjointGather), 'computeOutgoing'],
    ...(adjointGather ? { gatherAdjoint: [gatherAdjointShader(N), 'gatherAdjoint'] as [string, string] } : {}),
    ...(closeBounces
      ? {
          residual: [residualShader(N, CLOSE_THRESHOLD), 'residual'] as [string, string],
          sum: [sumShader(N), 'sum'] as [string, string],
          apply: [applyShader(N, CLOSE_THRESHOLD), 'apply'] as [string, string],
        }
      : {}),
    deposit: [depositShader(N), 'deposit'],
    faceDown: [faceDownShader(N), 'faceDown'],
    top: [topShader(N), 'top'],
    down: [downShader(N), 'down'],
    pixels: [pixelShader(N), 'pixels'],
  };
  return Object.fromEntries(
    Object.entries(all).map(([name, [code, entry]]) => [
      name,
      { ...touched(code.replaceAll('ADJOINT_GATHER', adjointGather ? '1' : '0')), entry },
    ]),
  );
}
