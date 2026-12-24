"""Shared worksheet guides and material CSF 2.0 review questions."""

GUIDES = {
    "PR.AA-03": (
        "Check how users, services and hardware each prove their identity.",
        (
            "How are users authenticated when accessing resources?",
            "How are services authenticated, including system-to-system connections?",
            "How is hardware authenticated as a device in its own right?",
        ),
    ),
    "PR.AA-02": (
        "Trace how an identity is checked and linked to credentials. "
        "Consider how the circumstances of the interaction affect both steps.",
        (
            "How is a claimed identity verified?",
            "How are credentials linked to the verified identity?",
            "How does the type of interaction affect the identity checks?",
            "How does the type of interaction affect how credentials are linked?",
        ),
    ),
    "PR.AA-05": (
        "Check how the policy defines, manages, enforces and reviews access rights. "
        "Look for limits on privileges and separation of incompatible duties.",
        (
            "Where does policy define access permissions, entitlements and authorizations?",
            "Who grants, changes and removes access rights, and under what conditions?",
            "How are access rights enforced, including restrictions and revocation?",
            "How are existing access rights reviewed for continued need?",
            "How does policy limit privileges to what each role needs?",
            "How does policy separate incompatible duties through access controls?",
        ),
    ),
}


QUESTIONS = {key: questions for key, (_, questions) in GUIDES.items()}
QUESTIONS.update(
    {
        "PR.AA-01": tuple(
            f"Does the organization manage identities and credentials for {entity}?"
            for entity in ("authorized users", "services", "hardware")
        ),
        "PR.AA-04": tuple(
            f"Are identity assertions {action}?" for action in ("protected", "conveyed", "verified")
        ),
        "PR.AA-06": tuple(
            f"Is physical access to assets {action} commensurate with risk?"
            for action in ("managed", "monitored", "enforced")
        ),
    }
)
