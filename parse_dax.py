"""Support module of the WARES simulator."""
import xml.etree.ElementTree as ET
NS = {'d': 'http://pegasus.isi.edu/schema/DAX'}
def parse_pegasus_dax(path, include_data_sizes=False):
    tree = ET.parse(path)
    root = tree.getroot()
    id_to_idx = {}
    task_work = []
    job_names = []
    job_uses = []
    jobs = root.findall('d:job', NS)
    for i, job in enumerate(jobs):
        jid = job.get('id')
        id_to_idx[jid] = i
        task_work.append(float(job.get('runtime')))
        job_names.append(job.get('name'))
        uses = []
        for use in job.findall('d:uses', NS):
            uses.append({'file': use.get('file'), 'link': use.get('link'), 'size': float(use.get('size') or 0.0)})
        job_uses.append(uses)
    edges = []
    for child_el in root.findall('d:child', NS):
        child_id = child_el.get('ref')
        child_idx = id_to_idx[child_id]
        for parent_el in child_el.findall('d:parent', NS):
            parent_idx = id_to_idx[parent_el.get('ref')]
            edges.append((parent_idx, child_idx))
    if not include_data_sizes:
        return (task_work, edges, job_names)
    produced_files = {use['file'] for uses in job_uses for use in uses if use['link'] == 'output' and use['file']}
    total_input_bytes = []
    external_input_bytes = []
    for uses in job_uses:
        inputs = [use for use in uses if use['link'] == 'input']
        total_input_bytes.append(sum((use['size'] for use in inputs)))
        external_input_bytes.append(sum((use['size'] for use in inputs if use['file'] not in produced_files)))
    return (task_work, edges, job_names, total_input_bytes, external_input_bytes)
