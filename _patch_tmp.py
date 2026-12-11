import io, sys

def patch(path, pairs):
    s = io.open(path, encoding="utf-8").read()
    for old, new in pairs:
        if s.count(old) != 1:
            print("MISMATCH", path, s.count(old), repr(old[:70])); sys.exit(1)
        s = s.replace(old, new)
    io.open(path, "w", encoding="utf-8", newline="").write(s)
    print("ok", path)

patch("apex3/reconciliation/reconciler.py", [
    ('''        # Brokers may omit a closed position altogether instead of reporting quantity 0.
        reported = {bp.symbol for bp in broker_positions if getattr(bp, "product", Product.MIS) == Product.MIS}
        for managed in list(self.sm.positions.values()):
            if (
                managed.symbol not in reported
                and managed.quantity > 0
                and managed.phase in (PositionPhase.OPEN_PROTECTED, PositionPhase.EXITING)
                and (managed.protective_order_id or managed.exit_order_id)
            ):
                self._handle_external_close(managed)

''', ''),
])
patch("apex3/strategy/engine.py", [
    ('''                            tag=make_broker_tag(self.session_tag, pos.symbol, "EXT"),
                            current_price=0.0,
                        )
''',
     '''                            tag=make_broker_tag(self.session_tag, pos.symbol, "EXT"),
                            # Last-resort reference only when no fresh quote exists; a resting exit
                            # priced this way is cancelled and re-priced by _reprice_stale_exit.
                            current_price=getattr(pos, "average_entry", 0.0),
                        )
'''),
])
