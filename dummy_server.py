#!/usr/bin/env python3
"""Spec-faithful dummy of the NXP Cup 2026 mission server.

Run (with the ROS 2 workspace sourced, sim/buggy nodes on the same domain):

    python3 dummy_server.py
    python3 dummy_server.py --invalid-first   # fail each zone's 1st attempt,
                                              # tests the creep-and-retry path
    python3 dummy_server.py --seed 42         # reproducible target sequence

Implements the handshake from the official "Server Communication" document:
  - quick-ack (spec: within 80 ms) of every buggy arrival, echoing the
    BUGGY's uid;
  - ~1 s verification delay, then a payload under the SERVER's OWN uid
    counter (independent of the buggy's counter, starts at 55);
  - the payload is re-sent every 1 s until the buggy acks it; after 5
    unacked retries the buggy is presumed disconnected and the run stops;
  - a duplicate arrival (same buggy uid, our ack or payload was lost) is
    quick-acked again and answered with the SAME payload, not re-verified;
  - sequence enforcement: the buggy must report "A" first, then the hospital
    the server assigned, then the next randomly chosen patient, and so on;
    after the third delivery the server answers "OK" (challenge complete),
    then expects "PARKED" and answers the final "OK".  Any other letter is
    answered "INVALID" (where negative marking would apply in the real run).
"""

import argparse
import random

import rclpy
from rclpy.node import Node
from synapse_msgs.msg import ServerCommunication

PATIENTS  = ['A', 'B', 'C']
HOSPITALS = ['X', 'Y', 'Z']

VERIFY_DELAY_SEC    = 1.0   # spec: "After Verification (About 1 second)"
PAYLOAD_RETRY_SEC   = 1.0   # spec: re-send after 1 s if the buggy did not ack
PAYLOAD_MAX_RETRIES = 5     # spec: then the buggy is presumed disconnected


class DummyServer(Node):
    def __init__(self, invalid_first: bool = False):
        super().__init__('dummy_server')
        self.pub = self.create_publisher(
            ServerCommunication, '/ServerCommunication', 10)
        self.create_subscription(
            ServerCommunication, '/ServerCommunication', self.on_message, 10)

        self.invalid_first = invalid_first
        self._invalid_given_for = set()  # letters already failed once (test mode)

        # ---- Mission state ----
        self.expected = 'A'              # letter the buggy must report next
        self.remaining = [p for p in PATIENTS if p != 'A']
        self.delivered = 0
        self.awaiting_parked = False
        self.finishing = False           # final OK sent, waiting for its ack
        self.run_over = False

        # ---- uid bookkeeping (spec: server runs its OWN counter) ----
        self.server_uid = 54             # first payload goes out as uid 55
        self.last_buggy_uid = None
        self.last_response = None        # (uid, text) — replayed on duplicates

        # ---- Pending payload awaiting the buggy's ack ----
        self.pending = None              # {'uid', 'text', 'retries'}
        self.retry_timer = None
        self.verify_timer = None

        self.get_logger().info(
            'Dummy NXP mission server up — buggy must go to A first.')

    # ------------------------------------------------------------------
    # Incoming traffic
    # ------------------------------------------------------------------

    def on_message(self, msg):
        if self.run_over:
            return
        if msg.dest != 2 or msg.src != 1:
            return                       # our own echo, or not addressed to us

        # Buggy's ack of our payload.
        if msg.ack == 1:
            if self.pending is not None and msg.uid == self.pending['uid']:
                self.get_logger().info(f'Buggy acked payload uid={msg.uid}.')
                self._clear_pending()
                if self.finishing:
                    self.get_logger().info('RUN COMPLETE — bonus part finished.')
                    self.run_over = True
            return

        if not msg.msg:
            return
        text = msg.msg.strip().upper()
        self.get_logger().info(f"Arrival: uid={msg.uid} msg='{text}'")

        # 1. Quick-ack immediately, echoing the BUGGY's uid.
        ack = ServerCommunication()
        ack.src, ack.dest, ack.uid, ack.ack, ack.msg = 2, 1, msg.uid, 1, ''
        self.pub.publish(ack)

        # 2. Duplicate arrival (our ack or payload was lost on the way):
        #    replay the SAME payload under the SAME server uid, no re-verify.
        if msg.uid == self.last_buggy_uid and self.last_response is not None:
            uid, resp = self.last_response
            self.get_logger().info(
                f"Duplicate arrival uid={msg.uid} — replaying '{resp}' (uid={uid}).")
            self._schedule_payload(resp, reuse_uid=uid)
            return
        self.last_buggy_uid = msg.uid

        # 3. Verify against the expected sequence, then answer after ~1 s.
        self._schedule_payload(self._verdict(text))

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def _verdict(self, text):
        # Test mode: fail each zone's first attempt so the buggy's INVALID
        # creep-and-retry recovery can be exercised end to end.
        if self.invalid_first and text == self.expected and \
                text not in self._invalid_given_for:
            self._invalid_given_for.add(text)
            self.get_logger().warn(f"[test] first '{text}' attempt -> INVALID")
            return 'INVALID'

        if text == 'PARKED':
            if self.awaiting_parked:
                self.get_logger().info('Parking verified — sending final OK.')
                self.finishing = True
                return 'OK'
            self.get_logger().warn(
                'PARKED before the challenge was finished -> INVALID')
            return 'INVALID'

        if text != self.expected:
            self.get_logger().warn(
                f"Buggy reported '{text}' but expected '{self.expected}' -> INVALID "
                '(negative marking would apply here)')
            return 'INVALID'

        # Correct letter at (nominally) the right place.
        if text in PATIENTS:
            hospital = random.choice(HOSPITALS)
            self.expected = hospital
            self.get_logger().info(
                f'Patient {text} verified — assigned hospital {hospital}.')
            return hospital

        # Hospital reached -> one delivery complete.
        self.delivered += 1
        if self.remaining:
            nxt = random.choice(self.remaining)
            self.remaining.remove(nxt)
            self.expected = nxt
            self.get_logger().info(
                f'Delivery {self.delivered}/3 verified — next patient {nxt}.')
            return nxt
        self.get_logger().info(
            'Delivery 3/3 verified — CHALLENGE COMPLETE, buggy may park.')
        self.awaiting_parked = True
        self.expected = 'PARKED'
        return 'OK'

    # ------------------------------------------------------------------
    # Payload delivery with the spec's retry loop
    # ------------------------------------------------------------------

    def _schedule_payload(self, text, reuse_uid=None):
        # A new arrival supersedes anything still awaiting its ack.
        self._cancel_verify()
        self._clear_pending()
        if reuse_uid is None:
            self.server_uid = (self.server_uid % 255) + 1  # wrap 1-255
            uid = self.server_uid
        else:
            uid = reuse_uid
        self.last_response = (uid, text)
        # Spec: about 1 second of verification before the payload goes out.
        self.verify_timer = self.create_timer(
            VERIFY_DELAY_SEC, lambda: self._send_payload(uid, text, first=True))

    def _send_payload(self, uid, text, first=False):
        if first:
            self._cancel_verify()
            self.pending = {'uid': uid, 'text': text, 'retries': 0}
            self.retry_timer = self.create_timer(
                PAYLOAD_RETRY_SEC, self._retry_payload)
        m = ServerCommunication()
        m.src, m.dest, m.uid, m.ack, m.msg = 2, 1, uid, 0, text
        self.pub.publish(m)
        self.get_logger().info(f"Payload -> uid={uid} msg='{text}'")

    def _retry_payload(self):
        if self.pending is None:
            self._cancel_retry()
            return
        self.pending['retries'] += 1
        if self.pending['retries'] > PAYLOAD_MAX_RETRIES:
            self.get_logger().error(
                f"Buggy never acked uid={self.pending['uid']} after "
                f'{PAYLOAD_MAX_RETRIES} retries — presumed disconnected. RUN STOPPED.')
            self._clear_pending()
            self.run_over = True
            return
        self.get_logger().warn(
            f"No ack for uid={self.pending['uid']} — resend "
            f"{self.pending['retries']}/{PAYLOAD_MAX_RETRIES}")
        self._send_payload(self.pending['uid'], self.pending['text'])

    # ------------------------------------------------------------------
    # Timer housekeeping
    # ------------------------------------------------------------------

    def _cancel_verify(self):
        if self.verify_timer is not None:
            self.destroy_timer(self.verify_timer)
            self.verify_timer = None

    def _cancel_retry(self):
        if self.retry_timer is not None:
            self.destroy_timer(self.retry_timer)
            self.retry_timer = None

    def _clear_pending(self):
        self._cancel_retry()
        self.pending = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--invalid-first', action='store_true',
                        help="answer INVALID to each zone's first attempt "
                             "(exercises the buggy's creep-and-retry recovery)")
    parser.add_argument('--seed', type=int, default=None,
                        help='seed the RNG for a reproducible target sequence')
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    rclpy.init()
    node = DummyServer(invalid_first=args.invalid_first)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
