"""Self-signed HTTPS certificate for sharing on a local network.

Browsers only allow camera access on HTTPS pages (or on localhost), so other computers on the Wi-Fi
need the server to speak HTTPS. The certificate covers localhost and every IPv4 address of this
computer; it is regenerated automatically when the computer gets a new address on the network.
Each browser shows a one-time warning because the certificate is not signed by a public authority.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import socket

from ml.paths import BACKEND_DIR

TLS_DIR = BACKEND_DIR / "data" / "tls"
CERT, KEY = TLS_DIR / "cert.pem", TLS_DIR / "key.pem"


def local_ipv4() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address used for outgoing traffic (the Wi-Fi address); nothing is sent
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def _covered(ips: list[str]) -> bool:
    if not (CERT.exists() and KEY.exists()):
        return False
    try:
        from cryptography import x509

        cert = x509.load_pem_x509_certificate(CERT.read_bytes())
        if cert.not_valid_after_utc < dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=7):
            return False
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        have = {str(a) for a in san.get_values_for_type(x509.IPAddress)}
        return set(ips) <= have
    except Exception:
        return False


def ensure_cert() -> tuple[str, str, list[str]]:
    """Return (cert_path, key_path, lan_ips), creating or refreshing the certificate when needed."""
    ips = local_ipv4()
    if not _covered(ips):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ISL Connect (local network)")])
        alt = [x509.DNSName("localhost"), x509.DNSName(socket.gethostname()),
               x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        alt += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
        now = dt.datetime.now(dt.timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
                .not_valid_after(now + dt.timedelta(days=730))
                .add_extension(x509.SubjectAlternativeName(alt), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .sign(key, hashes.SHA256()))
        TLS_DIR.mkdir(parents=True, exist_ok=True)
        KEY.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                          serialization.NoEncryption()))
        CERT.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(CERT), str(KEY), ips
