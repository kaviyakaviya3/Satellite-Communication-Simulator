import re
from functools import wraps
from flask import Flask, g, render_template, request, redirect, url_for, session, flash, Response, abort
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config
from database.db import connect, init_db
from services import link_service as ls
from services.reports import pdf_report, history_csv
from simulation.modulation import MODS, theoretical_ber, constellation, monte_carlo_ber
import numpy as np

def create_app(test_config=None):
    app = Flask(__name__); app.config.from_object(Config)
    if test_config: app.config.update(test_config)
    init_db(app.config["DATABASE"])

    def db():
        if "db" not in g: g.db = connect(app.config["DATABASE"])
        return g.db
    @app.teardown_appcontext
    def close(_):
        d = g.pop("db", None)
        if d: d.close()
    def login_required(f):
        @wraps(f)
        def w(*a, **k):
            if "uid" not in session: return redirect(url_for("login"))
            return f(*a, **k)
        return w

    @app.route("/")
    def index(): return redirect(url_for("dashboard" if "uid" in session else "login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            u, e, p = (request.form.get(x, "").strip() for x in ("username", "email", "password"))
            if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", u): flash("Username: 3-30 letters, digits or _.", "danger")
            elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e): flash("Invalid email.", "danger")
            elif len(p) < 8: flash("Password must be at least 8 characters.", "danger")
            elif db().execute("SELECT 1 FROM users WHERE username=? OR email=?", (u, e)).fetchone(): flash("Username or email already used.", "danger")
            else:
                db().execute("INSERT INTO users(username,email,password_hash) VALUES(?,?,?)", (u, e, generate_password_hash(p))); db().commit()
                flash("Registered. Please log in.", "success"); return redirect(url_for("login"))
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            r = db().execute("SELECT * FROM users WHERE username=?", (request.form.get("username", ""),)).fetchone()
            if r and check_password_hash(r["password_hash"], request.form.get("password", "")):
                session.clear(); session["uid"] = r["id"]; session["user"] = r["username"]; return redirect(url_for("dashboard"))
            flash("Invalid credentials.", "danger")
        return render_template("login.html")

    @app.route("/logout")
    def logout(): session.clear(); return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        uid = session["uid"]
        s = db().execute("SELECT COUNT(*) n, AVG(effective_snr_db) snr FROM simulations WHERE user_id=?", (uid,)).fetchone()
        ber = db().execute("SELECT AVG(m.ber) b FROM modulation_results m JOIN simulations s ON s.id=m.simulation_id WHERE s.user_id=? AND m.recommended=1", (uid,)).fetchone()["b"]
        last = db().execute("SELECT s.id,s.created_at,s.effective_snr_db,p.quality,m.modulation FROM simulations s JOIN prediction_results p ON p.simulation_id=s.id JOIN modulation_results m ON m.simulation_id=s.id AND m.recommended=1 WHERE s.user_id=? ORDER BY s.id DESC LIMIT 5", (uid,)).fetchall()
        al = db().execute("SELECT * FROM alerts WHERE user_id=? ORDER BY id DESC LIMIT 3", (uid,)).fetchall()
        return render_template("dashboard.html", stats=s, avg_ber=ber, recent=last, alerts=al)

    @app.route("/simulate", methods=["GET", "POST"])
    @login_required
    def simulate():
        vals, res, plot = dict(ls.DEFAULTS), None, None
        if request.method == "POST":
            raw = ls.random_params() if "random" in request.form else request.form
            try:
                res = ls.run_simulation(raw, app.config["MODEL_PATH"], app.config["TARGET_BER"], app.config["MARGIN_DB"])
                vals = res["params"]; sid = ls.save(db(), session["uid"], res)
                x = np.arange(-5, 31, 1.0)
                plot = dict(x=x.tolist(), curves={m: np.clip(theoretical_ber(m, x), 1e-9, 1).tolist() for m in MODS},
                            eff=res["effective_snr_db"],
                            const=[[float(z.real), float(z.imag)] for z in monte_carlo_ber(res["recommended"], res["effective_snr_db"], 400)[1]])
                res["id"] = sid
            except ls.ValidationError as e: flash(str(e), "danger"); vals = {**vals, **{k: v for k, v in request.form.items()}}
        return render_template("simulate.html", vals=vals, res=res, plot=plot, ranges=ls.RANGES)

    @app.route("/history")
    @login_required
    def history():
        q, a = "SELECT s.id,s.created_at,s.snr_db,s.effective_snr_db,p.quality,m.modulation,m.ber FROM simulations s JOIN prediction_results p ON p.simulation_id=s.id JOIN modulation_results m ON m.simulation_id=s.id AND m.recommended=1 WHERE s.user_id=?", [session["uid"]]
        f = {k: request.args.get(k, "") for k in ("from", "to", "quality")}
        if f["from"]: q += " AND date(s.created_at)>=?"; a.append(f["from"])
        if f["to"]: q += " AND date(s.created_at)<=?"; a.append(f["to"])
        if f["quality"]: q += " AND p.quality=?"; a.append(f["quality"])
        return render_template("history.html", rows=db().execute(q + " ORDER BY s.id DESC", a).fetchall(), f=f)

    def own_sim(sid):
        s = db().execute("SELECT * FROM simulations WHERE id=? AND user_id=?", (sid, session["uid"])).fetchone()
        if not s: abort(404)
        return s, db().execute("SELECT * FROM prediction_results WHERE simulation_id=?", (sid,)).fetchone(), db().execute("SELECT * FROM modulation_results WHERE simulation_id=?", (sid,)).fetchall()

    @app.route("/history/<int:sid>")
    @login_required
    def detail(sid):
        s, p, m = own_sim(sid); return render_template("detail.html", s=s, p=p, mods=m)

    @app.route("/history/<int:sid>/delete", methods=["POST"])
    @login_required
    def delete(sid):
        own_sim(sid); db().execute("DELETE FROM simulations WHERE id=?", (sid,)); db().commit(); flash("Deleted.", "success"); return redirect(url_for("history"))

    @app.route("/history/clear", methods=["POST"])
    @login_required
    def clear():
        db().execute("DELETE FROM simulations WHERE user_id=?", (session["uid"],)); db().commit(); return redirect(url_for("history"))

    @app.route("/export.csv")
    @login_required
    def export_csv():
        rows = db().execute("SELECT s.*,p.quality,p.confidence,m.modulation recommended_modulation,m.ber recommended_ber FROM simulations s JOIN prediction_results p ON p.simulation_id=s.id JOIN modulation_results m ON m.simulation_id=s.id AND m.recommended=1 WHERE s.user_id=? ORDER BY s.id", (session["uid"],)).fetchall()
        return Response(history_csv(rows), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=simulation_history.csv"})

    @app.route("/report/<int:sid>.pdf")
    @login_required
    def report(sid):
        s, p, m = own_sim(sid)
        return Response(pdf_report(s, p, m), mimetype="application/pdf", headers={"Content-Disposition": f"inline; filename=report_{sid}.pdf"})

    @app.route("/about")
    @login_required
    def about(): return render_template("about.html")
    return app

if __name__ == "__main__":
    create_app().run(debug=False)
