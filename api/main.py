"""
WifiSnoop API Server — FastAPI + WebSocket for real-time data
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from aggregator.config import NODES

logger = logging.getLogger(__name__)

# Shared state (replaced by Redis in production)
state = {
    'presence': {'state': 'empty', 'confidence': 0.0, 'motion_score': 0.0},
    'pose': None,
    'room': None,
    'nodes': {str(k): v for k, v in NODES.items()},
    'connected_ws': set(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info('WifiSnoop API starting')
    yield
    logger.info('WifiSnoop API shutting down')


app = FastAPI(
    title='WifiSnoop',
    version='0.1.0',
    description='WiFi CSI-based human detection and pose estimation API',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


# --- REST Endpoints ---

class PresenceResponse(BaseModel):
    state: str
    confidence: float
    motion_score: float
    timestamp: float


class NodeInfo(BaseModel):
    name: str
    role: str
    position: list[float]


@app.get('/api/health')
async def health():
    return {'status': 'ok', 'timestamp': time.time()}


@app.get('/api/presence', response_model=PresenceResponse)
async def get_presence():
    return PresenceResponse(
        state=state['presence']['state'],
        confidence=state['presence']['confidence'],
        motion_score=state['presence']['motion_score'],
        timestamp=time.time(),
    )


@app.get('/api/nodes')
async def get_nodes():
    return state['nodes']


@app.get('/api/pose')
async def get_pose():
    return state['pose'] or {'keypoints': None, 'posture': 'unknown'}


@app.get('/api/room')
async def get_room():
    return state['room'] or {'points': [], 'num_rooms': 0}


@app.post('/api/calibrate')
async def calibrate():
    """Trigger empty-room baseline calibration"""
    # TODO: signal preprocessor to calibrate
    return {'status': 'calibrating', 'message': 'Stand clear of sensing area'}


# --- WebSocket for real-time streaming ---

@app.websocket('/ws/stream')
async def websocket_stream(ws: WebSocket):
    await ws.accept()
    state['connected_ws'].add(ws)
    try:
        while True:
            # Send current state every 100ms
            await ws.send_json({
                'type': 'state',
                'timestamp': time.time(),
                'presence': state['presence'],
                'pose': state['pose'],
            })
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        state['connected_ws'].discard(ws)


@app.websocket('/ws/csi')
async def websocket_csi(ws: WebSocket):
    """Raw CSI data stream for visualization"""
    await ws.accept()
    try:
        while True:
            # TODO: pipe preprocessed CSI features here
            await ws.send_json({
                'type': 'csi',
                'timestamp': time.time(),
                'data': None,  # Filled by aggregator pipeline
            })
            await asyncio.sleep(0.05)  # 20 Hz
    except WebSocketDisconnect:
        pass
