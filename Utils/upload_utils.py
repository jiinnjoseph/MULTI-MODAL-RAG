import hashlib


def _file_signature(uploaded_file):
    if uploaded_file is None:
        return None

    data = uploaded_file.getvalue()

    return (
        uploaded_file.name,
        hashlib.sha256(data).hexdigest(),
    )


def _upload_signature(*uploaded_files):
    return tuple(
        _file_signature(file)
        for file in uploaded_files
    )