"""Only independently locked releases belong in this allowlist."""

from cross_domain.freeze import OUT

SEALED = {
    "26A": OUT,
    "27A": "9cbe41566d53aee58d8fa43dae0f4d5a113ab57b55a62887dd120f3b42d31fec",
    "30A": "9cfdca52f5e1503d9026b480fda57afd8df040039b48b6e63f87eb24572b85d9",
    "60A": "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82",
    "65A": "c50fab977941771e02ee7a626418bec7cd297a440be82c1ce988adcfe073682e",
}
