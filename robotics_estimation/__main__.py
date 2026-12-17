from argparse import ArgumentParser
import json
import math
from . import predict, update


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--backend", choices=["numpy", "cpp"], default="numpy")
    a = parser.parse_args()
    if not math.isfinite(a.variance) or a.variance <= 0:
        parser.error("variance must be finite and positive")
    x, p = predict(
        [0.0, 1.0],
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 1.0], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 0.0]],
        a.backend,
    )
    x, p, nis, ok = update(x, p, [2.0], [[1.0, 0.0]], [[a.variance]], backend=a.backend)
    print(
        json.dumps(dict(state=x.tolist(), covariance=p.tolist(), nis=nis, accepted=ok))
    )


if __name__ == "__main__":
    main()
