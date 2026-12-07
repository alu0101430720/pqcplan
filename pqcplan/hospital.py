"""Case study: a stylised general hospital (Sections 7.1-7.4 of the paper).

There is no real inventory; the case is structured according to ENISA's
procurement guidelines and calibrated with citable sources:
  - Assets: procurement types of ENISA, "Procurement guidelines for the
    cybersecurity of hospitals and healthcare providers" (July 2026, Section 2.2
    and Annex A): clinical information systems (HIS-EMR, LIS, RIS-PACS,
    pharmacy, CPOE), medical devices, network equipment, remote care, mobile
    devices, identification systems, BMS/ICS and cloud. The guideline also
    motivates:
      * remote vendor maintenance over a "VPN with MFA" (Section 3, Source):
        VPN -> imaging modalities, monitors, pumps and BMS;
      * the hospital controls the encryption keys of the cloud service
        (GENERAL-09, SOURCE-03): HSM -> cloud;
      * updates "digitally signed and verified": signature risk on the imaging
        modalities;
      * identification systems (Annex A): staff card readers and biometrics,
        with PKI certificates and enrolment in the directory.
  - Imaging architecture and its dependencies: NIST SP 1800-24, "Securing
    Picture Archiving and Communication System" (2020): modalities -> RIS
    (worklist) and PACS/VNA (DICOM), PACS <-> HIS (HL7), VNA -> cloud, Active
    Directory and PKI (TLS certificates of servers and devices), remote vendor
    access.
  - Confidentiality lifetime L: Spanish Law 41/2002, art. 17 (clinical record,
    at least 5 years after discharge); several regions set 15 years (e.g.
    Catalonia, Law 21/2000). Genetic and biobank data: sensitive for life.
    Billing: 6 years (Commercial Code, art. 30). Payroll: 4 years (General Tax
    Law, limitation period).
  - Value V: assumed, in proportion to the volume and sensitivity of the data
    of each system; the electronic health record, which holds the data of all
    patients, is the most valuable asset.
  - CRQC arrival: the scenarios of Section 3.5 (Mosca and Piani).
  - Vendor dates: assumed. TLS with ML-KEM already available in libraries
    (OpenSSL 3.5); vendor clinical software, 12-24 months; medical devices,
    36-48 months because of their certification cycle.
  - lambda, tau, h, efforts and staff: assumptions within the value bands of
    Shaw (2026). Robustness to these assumptions is measured with the
    parameter-error experiment.

NOTE: stylised case, not a real inventory.
Time unit: month. Arc convention: (a, b) = b depends on a.
"""
from __future__ import annotations

import math

from .instance import Arc, Asset, Instance, Worker
from .preprocess import prepare

_MAINT = "Remote vendor maintenance over a VPN with MFA (ENISA 2026)"

# id: (name, category, effort in person-months, V, tau, h, L, lam, omega,
#      kem, sig, vendor date (month), proxy, alpha, justification)
PARAMS = {
    # Identity and PKI
    "ad": ("Active Directory / Kerberos", "identity", 4.0, 1e6, 0.3, 0.3, 2, 0.10, 1e6, True, True, 6,
           False, 1, "Credentials and tickets; PQC support in the operating system assumed after 6 months"),
    "pki": ("Internal PKI (CA)", "identity", 3.0, 1e5, 0.3, 0.3, 2, 0.02, 5e6, False, True, 0, False, 1,
            "Issues certificates for servers and devices (NIST SP 1800-24): signature only"),
    "hsm": ("HSM / key store", "identity", 1.5, 1e6, 0.2, 0.2, 15, 0.01, 1e6, True, True, 12,
            False, 1, "Encryption keys at rest and signing keys; PQC firmware assumed after 12 months"),
    "mfa": ("MFA / RADIUS", "identity", 1.0, 1e5, 1.0, 0.5, 1, 0.10, 2e5, True, True, 0, False, 1,
            "Second factor for privileged access (NIST SP 1800-24)"),
    # Clinical information systems (ENISA, Table 1)
    "his": ("HIS / electronic health record", "clinical", 8.0, 7e6, 0.2, 0.5, 15, 0.10, 1e5, True,
            False, 18, False, 1, "Data of all patients; L = 15 years (Law 41/2002 and regional rules)"),
    "hl7": ("HL7/FHIR integration engine", "clinical", 4.0, 2e6, 1.0, 0.5, 15, 0.05, 0, True, False, 12,
            False, 1, "All clinical messages go through it"),
    "lis": ("LIS (laboratory)", "clinical", 3.0, 2e6, 0.5, 0.5, 15, 0.05, 0, True, False, 12, False, 1,
            "Laboratory results"),
    "ris": ("RIS (radiology)", "clinical", 2.0, 1e6, 0.5, 0.5, 15, 0.05, 0, True, False, 12, False, 1,
            "Appointments, worklists and radiology reports"),
    "pacs": ("PACS", "clinical", 4.0, 3e6, 0.5, 0.5, 15, 0.05, 0, True, False, 12, False, 1,
             "Diagnostic imaging (NIST SP 1800-24)"),
    "vna": ("VNA (image archive)", "clinical", 3.0, 3e6, 0.1, 0.5, 15, 0.05, 0, True, False, 12,
            False, 1, "Long-term image archive"),
    "cpoe": ("Order entry (CPOE)", "clinical", 2.0, 1e6, 0.5, 0.5, 15, 0.05, 2e5, True, True, 18, False,
             1, "Signed medical orders"),
    "pharmacy": ("Pharmacy and dispensing", "clinical", 2.0, 5e5, 0.5, 0.5, 5, 0.05, 2e5, True, True, 18,
                 False, 1, "Dispensing and drug libraries of the pumps"),
    "eprescription": ("Electronic prescription", "clinical", 2.0, 1e6, 1.0, 1.0, 5, 0.10, 2e6, True, True,
                      24, False, 1, "Prescription signing and exchange with the regional service"),
    "national_ehr": ("National health-record exchange", "clinical", 2.0, 2e6, 1.0, 1.0, 15, 0.05, 5e5,
                     True, True, 24, False, 1,
                     "Digital clinical record of the national health system; depends on the ministry's schedule"),
    "signing": ("Report signing platform", "corp", 3.0, 1e5, 0.5, 0.5, 2, 0.02, 3e6, False, True,
                12, False, 1, "Signed reports and consents; qualified PQC certificates assumed after 12 months"),
    # Data
    "biobank": ("Biobank / genomic data", "data", 2.0, 5e6, 0.1, 0.3, 50, 0.02, 0, True, False, 0,
                False, 1, "Genetic data: sensitive for life"),
    "backup": ("Off-site backups", "data", 2.0, 7e6, 0.1, 0.8, 15, 0.05, 0, True, False, 6,
               False, 1, "Backups of the whole clinical record sent off site"),
    "cloud": ("Cloud storage", "data", 1.5, 3e6, 0.2, 0.8, 15, 0.05, 0, True, False, 0, False,
              1, "Archive tier of the VNA (NIST SP 1800-24); provider's PQC TLS available"),
    # Remote and mobile care
    "portal": ("Patient portal and app", "web", 3.0, 2e6, 1.0, 1.0, 15, 0.20, 0, True, False, 0, False,
               1, "Exposed to the Internet: reports and results"),
    "telemed": ("Telemedicine", "web", 1.5, 5e5, 1.0, 1.0, 5, 0.20, 0, True, False, 12, False, 1,
                "Video consultation"),
    "remote_monitoring": ("Remote monitoring", "device", 2.0, 5e5, 1.0, 1.0, 5, 0.10, 2e5, True, True,
                          24, True, 0.5, "Home devices; admits a gateway with a PQC tunnel"),
    # Medical devices
    "modalities": ("Imaging modalities (CT, MRI)", "device", 4.0, 1e6, 1.0, 0.5, 15, 0.05,
                   3e5, True, True, 36, True, 0.3,
                   "DICOM to PACS; admits network encryption in front (NIST SP 1800-24); "
                   "signed updates (ENISA 2026)"),
    "monitors": ("ICU and operating-theatre monitors", "device", 4.0, 1e5, 1.0, 0.3, 1, 0.05, 5e5, True,
                 True, 48, True, 0.3, "Vital signs to the record; long certification cycle"),
    "pumps": ("Infusion pumps", "device", 4.0, 1e4, 1.0, 0.3, 1, 0.02, 1e6, False, True, 48, False,
              1, "Signature of the firmware and of the drug libraries"),
    # Network
    "vpn": ("Remote-access VPN", "network", 1.5, 2e6, 1.0, 1.0, 5, 0.20, 0, True, False, 0, False, 1,
            "Remote work and vendor support"),
    "vpn_sites": ("Site-to-site VPN", "network", 2.0, 3e6, 1.0, 1.0, 15, 0.10, 0, True, False, 0,
                  False, 1, "Primary care centres and external radiology"),
    "wifi": ("Corporate Wi-Fi (802.1X)", "network", 2.0, 2e5, 1.0, 1.0, 1, 0.20, 2e5, True, True, 12,
             False, 1, "EAP-TLS with certificates"),
    "fw": ("Firewall with TLS inspection", "network", 2.0, 5e5, 1.0, 0.5, 1, 0.05, 0, True, False, 12,
           False, 1, "Must understand the new algorithms before the services do"),
    "lb": ("TLS reverse proxy (web publishing)", "network", 1.0, 2e6, 1.0, 1.0, 5, 0.20, 0, True, False,
           0, False, 1, "Terminates the TLS of the published services"),
    # Corporate
    "email": ("E-mail", "corp", 2.0, 1e6, 1.0, 1.0, 10, 0.20, 2e5, True, True, 6, False, 1,
              "Internal communications and with patients"),
    "erp": ("ERP and billing", "corp", 3.0, 5e5, 0.5, 0.5, 6, 0.05, 1e5, True, True, 12, False, 1,
            "Billing: 6 years (Commercial Code)"),
    "hr": ("Payroll and HR", "corp", 1.5, 5e5, 0.5, 0.5, 4, 0.05, 0, True, False, 12, False, 1,
           "Payroll: 4 years (General Tax Law)"),
    "building": ("Building management and access", "device", 1.5, 1e5, 1.0, 0.3, 1, 0.05, 2e5, True, True,
                 24, False, 1, "Access control and HVAC (ENISA: BMS/ICS)"),
    "ident": ("Staff card readers and biometrics", "identity", 1.5, 1e5, 0.5, 0.3,
              1, 0.05, 5e5, True, True, 24, False, 1,
              "Identification systems (ENISA 2026, Annex A): authenticate staff with the certificates "
              "on their cards; manufacturer firmware assumed after 24 months"),
}

# Assumed staff of a hospital IT department. Worker ids are compared as strings
# to break ties between equivalent modes, so their alphabetical order matters.
WORKERS = {
    "pki": ("PKI and identity specialist", {"identity": 1.8, "network": 1.0, "corp": 1.0}),
    "rnet1": ("Network engineer", {"network": 1.8, "device": 0.7, "web": 1.0}),
    "rnet2": ("Network technician", {"network": 1.0, "corp": 0.7}),
    "integ": ("HL7/FHIR integration engineer", {"clinical": 1.5, "device": 0.8, "web": 1.0}),
    "clin1": ("Clinical systems analyst", {"clinical": 1.2, "web": 0.8}),
    "clin2": ("Clinical systems analyst", {"clinical": 1.0, "corp": 0.8}),
    "bio": ("Clinical engineering (biomedical)", {"device": 1.5, "network": 0.6}),
    "sys": ("Systems administrator", {"corp": 1.5, "identity": 1.0, "data": 1.0, "network": 0.7}),
    "data": ("Data and backup administrator", {"data": 1.8, "clinical": 0.6}),
}

# Arcs: (src, dst, type, strict, proxiable, note). dst depends on src.
ARCS = [
    ("hsm", "pki", "U", True, False, "The CA keeps its keys in the HSM"),
    ("pki", "ad", "U", True, False, "Certificates of the domain controllers"),
    ("pki", "lb", "U", True, False, "Server certificates (NIST SP 1800-24)"),
    ("pki", "vpn", "U", True, False, "VPN certificates"),
    ("pki", "vpn_sites", "U", True, False, "VPN certificates"),
    ("pki", "wifi", "U", True, False, "EAP-TLS"),
    ("pki", "signing", "U", True, False, "Signing certificates"),
    ("pki", "pacs", "U", True, False, "Certificates of PACS and VNA (NIST SP 1800-24)"),
    ("pki", "his", "U", True, False, "Server certificates"),
    ("ad", "his", "U", False, False, "User authentication"),
    ("ad", "pacs", "U", False, False, "Authentication and roles (NIST SP 1800-24)"),
    ("ad", "email", "U", False, False, "Authentication"),
    ("ad", "vpn", "U", False, False, "Authentication"),
    ("ad", "mfa", "U", False, False, "User directory of the second factor"),
    ("fw", "lb", "U", False, False, "TLS inspection must accept the new algorithms"),
    ("fw", "vpn", "U", False, False, "TLS inspection must accept the new algorithms"),
    ("his", "hl7", "B", False, False, "Bilateral HL7 interfaces between the record and the engine"),
    ("hl7", "lis", "U", False, False, "Results and requests over HL7"),
    ("hl7", "ris", "U", False, False, "Requests and reports over HL7 (NIST SP 1800-24)"),
    ("hl7", "cpoe", "U", False, False, "Orders"),
    ("hl7", "pharmacy", "U", False, False, "Dispensing"),
    ("hl7", "monitors", "U", False, False, "Vital signs"),
    ("ris", "modalities", "U", False, False, "DICOM worklist (NIST SP 1800-24)"),
    ("pacs", "modalities", "U", False, False, "DICOM image transfer"),
    ("pacs", "vna", "B", False, False, "PACS and VNA share the image storage"),
    ("cloud", "vna", "U", False, False, "The VNA archives in the cloud (NIST SP 1800-24)"),
    ("cloud", "backup", "U", False, False, "Backups in the cloud"),
    ("his", "backup", "N", False, False, "Backups can coexist with two versions"),
    ("lis", "biobank", "U", False, False, "Samples and results"),
    ("lb", "portal", "U", True, False, "The portal is published behind the reverse proxy"),
    ("his", "portal", "U", False, False, "The portal shows reports from the record"),
    ("portal", "telemed", "U", False, False, "Access to video consultation from the portal"),
    ("portal", "remote_monitoring", "U", False, False, "Home data enter through the portal"),
    ("signing", "eprescription", "U", True, False, "Prescriptions are signed"),
    ("cpoe", "eprescription", "U", False, False, "Prescribing"),
    ("national_ehr", "eprescription", "N", False, False, "Regional interoperability, negotiable"),
    ("his", "national_ehr", "U", False, False, "The record publishes to the national system"),
    ("pharmacy", "pumps", "U", False, False, "Signed drug libraries"),
    ("vpn_sites", "ris", "N", False, False, "External radiology; negotiable"),
    ("mfa", "vpn", "U", False, False, "Second factor on the VPN"),
    ("ad", "erp", "U", False, False, "Authentication"),
    ("ad", "hr", "U", False, False, "Authentication"),
    ("ad", "building", "N", False, False, "Access cards"),
    ("email", "portal", "N", False, False, "Notices to patients; negotiable"),
    ("vpn", "modalities", "U", False, False, _MAINT),
    ("vpn", "monitors", "U", False, False, _MAINT),
    ("vpn", "pumps", "U", False, False, _MAINT),
    ("vpn", "building", "U", False, False, _MAINT + "; BMS/ICS"),
    ("hsm", "cloud", "U", False, False, "The hospital controls the encryption keys of the cloud (ENISA 2026)"),
    ("pki", "ident", "U", True, False, "Certificates of the staff cards"),
    ("ad", "ident", "U", False, False, "Staff enrolment and authorisation in the directory"),
]


def build(T: int | None = None, gamma: float = 1.3, t0: float = 1.0) -> Instance:
    """Hospital instance (34 assets, 51 arcs) following ENISA's 2026 guidelines."""
    assets = []
    for aid, p in PARAMS.items():
        (name, cat, _E, V, tau, h, L, lam, omega, kem, sig, rel, prox, alpha, _note) = p
        assets.append(Asset(aid, name, cat, V=V, tau=tau, h=h, L=L, lam=lam, omega=omega,
                            kem_vulnerable=kem, sig_vulnerable=sig, classical_criticality=lam * V,
                            release=rel, proxy_allowed=prox, proxy_alpha=alpha))
    workers = [Worker(w, name) for w, (name, _) in WORKERS.items()]
    durations, pdur, rdur = {}, {}, {}
    for w, (_, eta) in WORKERS.items():
        durations[w], pdur[w], rdur[w] = {}, {}, {}
        for aid, p in PARAMS.items():
            cat, E = p[1], p[2]
            if cat in eta:
                t = max(1, math.ceil(E / eta[cat]))
                durations[w][aid] = t
                if p[12]:
                    pdur[w][aid] = max(1, math.ceil(0.3 * t))
                    rdur[w][aid] = max(1, math.ceil(0.15 * t))
    arcs = [Arc(s, d, typ, strict, prox, note) for s, d, typ, strict, prox, note in ARCS]
    inst = Instance("hospital", assets, workers, arcs, durations, T=T or 10**3,
                    period_years=1 / 12, discount=0.03, scenario="mixture", t0=t0,
                    kappa_max=2, proxy_durations=pdur, retire_durations=rdur,
                    learning_theta={c: 0.75 for c in {p[1] for p in PARAMS.values()}},
                    meta={"source": "ENISA (2026), NIST SP 1800-24, Law 41/2002; "
                                    "assumed parameters",
                          "justification": {k: v[-1] for k, v in PARAMS.items()},
                          "note": "stylised case, not a real inventory"})
    if T is None:
        P = prepare(inst, costs=False)
        inst.T = math.ceil(gamma * max(P.lb_struct, P.lb_cap))
    return inst
