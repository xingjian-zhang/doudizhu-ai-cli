"""Check selected traces and play both continuations on the actual deal with frozen raw ResNet."""

import json
import sys
from pathlib import Path
from collections import Counter
from research import report_eval as bench
from research.provenance import write_json
from doudizhu_ai.state import GameState, classic_terminal_score
from doudizhu_ai.cards import legal_actions
from doudizhu_ai.simulation import game_from_deal, choose_resnet_action


def finish(game, action, seat):
    history = []
    game = game.clone()
    while True:
        assert action in legal_actions(game.hands[game.pos], game.last_move)
        history.append([game.pos, action])
        winner = game.step(action)
        if winner:
            scores = classic_terminal_score(
                winner=winner,
                bomb_count=game.bomb_count,
                landlord_moves=game.landlord_moves,
                peasant_moves=game.peasant_moves,
            )
            return dict(
                score=scores[seat] / (2 if seat == "landlord" else 1), history=history
            )
        action = choose_resnet_action(game.to_state(), bench.raw)


def main():
    source = Path(sys.argv[1])
    cases = json.loads(Path(sys.argv[2]).read_text())
    deals = json.loads((source / "deals.json").read_text())
    bench.initialize()
    result = []
    for c in cases:
        state = GameState.from_dict(c["source"]["state"])
        original = sorted(state.hand + state.played_cards[state.position])
        match = [i for i, d in enumerate(deals[:48]) if d[state.position] == original]
        if len(match) != 1:
            raise ValueError(("nonunique source", original, match))
        game = game_from_deal(deals[match[0]])
        for pos, action in state.action_seq:
            assert game.pos == pos and action in legal_actions(
                game.hands[pos], game.last_move
            )
            assert not game.step(action)
        assert game.to_state().to_dict() == state.to_dict()
        runs = [finish(game, a, state.position) for a in c["moves"]]
        result.append(
            dict(
                deal=match[0],
                hands=game.hands,
                runs=runs,
                delta=runs[1]["score"] - runs[0]["score"],
            )
        )
    print(Counter(r["delta"] for r in result))
    write_json(Path(sys.argv[3]), result)


if __name__ == "__main__":
    main()
