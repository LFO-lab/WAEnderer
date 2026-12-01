/** Corpus-bound controls for scalar descriptor navigation. */
class DescriptorControls {
    constructor(send) {
        this.send = send;
        this.list = document.getElementById('descriptor-axes');
        this.template = document.getElementById('descriptor-axis-template');
        this.addButton = document.getElementById('descriptor-add');
        this.scaleNote = document.getElementById('descriptor-scale-note');
        this.error = document.getElementById('descriptor-controls-error');
        this.corpus = null;
        this.rows = [];
        this.targets = {};
        this.accepted = {};
        this.played = null;
        this.revision = -1;
        this.sequence = 0;
        this.inFlight = null;
        this.dirty = false;
        this.sendFrame = null;
        this.addButton.addEventListener('click', () => this.addAxis());
    }

    get bindingId() { return this.corpus?.binding_id ?? null; }
    get available() { return Boolean(this.corpus?.available); }
    get unavailableReason() { return this.corpus?.reason || 'Load a corpus to use descriptor controls.'; }

    bind(corpus) {
        const nextId = corpus?.binding_id ?? null;
        if (nextId === this.bindingId) {
            if (corpus) this.acceptSnapshot(corpus);
            return false;
        }
        this.cancelSend();
        this.corpus = corpus ?? null;
        this.inFlight = null;
        this.dirty = false;
        this.played = null;
        this.revision = -1;
        this.accepted = {};
        this.targets = {};
        this.setError(null);
        this.scaleNote.hidden = this.corpus?.scale !== 'approximate';
        this.acceptSnapshot(corpus);
        this.render();
        return true;
    }

    update(corpus, navigation, running) {
        if (!this.bindingId || corpus?.binding_id !== this.bindingId) return;
        const played = corpus.played;
        this.played = running && navigation.mode === 'descriptors' && navigation.clock === 'audio_render'
            && played?.index === navigation.index ? played : null;
        this.acceptSnapshot(corpus);
        this.renderPlayback();
    }

    acceptSnapshot(snapshot) {
        if (!Number.isInteger(snapshot?.revision) || snapshot.revision <= this.revision) return;
        this.revision = snapshot.revision;
        this.accepted = snapshot.targets;
        if (this.inFlight === null && !this.dirty) {
            this.targets = this.accepted;
            this.render();
        }
    }

    acknowledge(message) {
        if (message.binding_id !== this.bindingId || message.sequence !== this.inFlight) return;
        this.acceptSnapshot(message);
        this.inFlight = null;
        this.setError(message.ok ? null : message.error);
        if (this.dirty) this.schedule();
        else {
            this.targets = this.accepted;
            this.render();
        }
    }

    setError(error) {
        this.error.textContent = error || '';
        this.error.hidden = !error;
    }

    targetFor(axis) {
        return this.played?.values[axis] ?? this.corpus.catalog.find(item => item.id === axis).default_target;
    }

    addAxis() {
        if (this.addButton.disabled) return;
        const next = this.corpus.catalog.find(axis => !Object.hasOwn(this.targets, axis.id));
        if (!next) return;
        this.edit({ ...this.targets, [next.id]: this.targetFor(next.id) });
        this.rows.at(-1).choice.focus();
        this.flush();
    }

    edit(targets) {
        this.targets = targets;
        this.dirty = true;
        this.setError(null);
        this.render();
        this.schedule();
    }

    schedule() {
        if (this.sendFrame !== null || this.inFlight !== null) return;
        this.sendFrame = requestAnimationFrame(() => this.flush());
    }

    cancelSend() {
        if (this.sendFrame !== null) cancelAnimationFrame(this.sendFrame);
        this.sendFrame = null;
    }

    flush() {
        this.cancelSend();
        if (!this.dirty || this.inFlight !== null || !this.available) return;
        const sequence = ++this.sequence;
        const axes = Object.entries(this.targets).map(([id, target]) => ({ id, target }));
        if (this.send({ type: 'descriptor_controls', binding_id: this.bindingId, sequence, axes })) {
            this.dirty = false;
            this.inFlight = sequence;
        }
    }

    createRow(id, index, ids) {
        const row = this.template.content.firstElementChild.cloneNode(true);
        row.dataset.axis = id;
        const choice = row.querySelector('select');
        const input = row.querySelector('input');
        const remove = row.querySelector('button');
        const label = this.corpus.catalog.find(axis => axis.id === id).label;
        for (const axis of this.corpus.catalog) {
            const option = document.createElement('option');
            option.value = axis.id;
            option.textContent = axis.label;
            option.disabled = axis.id !== id && ids.includes(axis.id);
            choice.append(option);
        }
        choice.value = id;
        choice.setAttribute('aria-label', `Descriptor axis ${index + 1}`);
        input.setAttribute('aria-label', `${label} target`);
        remove.setAttribute('aria-label', `Remove ${label}`);
        remove.disabled = ids.length === 1;

        choice.addEventListener('change', () => {
            const next = choice.value;
            if (Object.hasOwn(this.targets, next)) return;
            const entries = Object.entries(this.targets).map(entry =>
                entry[0] === id ? [next, this.targetFor(next)] : entry);
            this.edit(Object.fromEntries(entries));
            this.rows[index].choice.focus();
            this.flush();
        });
        input.addEventListener('input', () => this.edit({ ...this.targets, [id]: input.valueAsNumber }));
        input.addEventListener('change', () => this.flush());
        remove.addEventListener('click', () => {
            const targets = { ...this.targets };
            delete targets[id];
            this.edit(targets);
            this.rows[Math.min(index, this.rows.length - 1)].choice.focus();
            this.flush();
        });
        return {
            id, row, choice, input,
            target: row.querySelector('.descriptor-target-value'),
            marker: row.querySelector('.descriptor-playback-marker'),
            played: row.querySelector('.descriptor-played-value'),
        };
    }

    render() {
        const ids = this.available ? Object.keys(this.targets) : [];
        if (ids.length !== this.rows.length || ids.some((id, index) => id !== this.rows[index].id)) {
            this.rows = ids.map((id, index) => this.createRow(id, index, ids));
            this.list.replaceChildren(...this.rows.map(row => row.row));
        }
        this.addButton.disabled = !this.available
            || ids.length >= Math.min(this.corpus.max_active_axes, this.corpus.catalog.length);
        for (const row of this.rows) {
            const target = this.targets[row.id];
            if (row.input.valueAsNumber !== target) row.input.value = target;
            row.target.textContent = target.toFixed(2);
        }
        this.renderPlayback();
    }

    renderPlayback() {
        for (const row of this.rows) {
            const value = this.played?.values[row.id];
            const visible = Number.isFinite(value);
            row.marker.hidden = row.played.hidden = !visible;
            if (visible) {
                row.marker.style.left = `${100 * value}%`;
                row.played.firstElementChild.textContent = value.toFixed(2);
            }
        }
    }
}
